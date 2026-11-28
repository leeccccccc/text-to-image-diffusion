"""Milestone 3 model variants: other embedding-injection methods and fine-tuning strategies.

All variants expose the same interface as `ClipCapModel`, so the decoders in
`decoding.py` work unchanged:

    cond   = model.get_prefix(image_features)      # [B, n, 768] conditioning tensor
    logits = model.logits(cond, input_ids)         # next-token logits, last position = next word
    nll, n = model.loss(image_features, input_ids, attention_mask)

Injection methods
    ClipCapModel (model.py)   prefix conditioning: k mapped CLIP vectors prepended to the word embeddings
    ClipCrossAttnModel        cross-attention: GPT-2 blocks get new cross-attention layers that read
                              either k mapped vectors (pooled CLIP embedding) or the 50 CLIP patch tokens

Fine-tuning strategies (all on prefix conditioning, k = 10)
    full fine-tuning          ClipCapModel(freeze_gpt2=False)          mapper + all GPT-2 weights
    frozen GPT-2              ClipCapModel(freeze_gpt2=True)           mapper only (input-layer prefix)
    LoRA                      ClipCapLoRAModel                         mapper + low-rank adapters, GPT-2 frozen
    prefix tuning             ClipPrefixTuningModel                    image -> key/value prefixes in every
                                                                       layer (Li & Liang 2021), GPT-2 frozen
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache, GPT2Config, GPT2LMHeadModel

from .model import ClipCapModel, MLPMapper

BOS = 50256  # GPT-2 has no BOS token; <|endoftext|> is used as the start token


def _token_loss(pred, input_ids, attention_mask):
    """Summed NLL of the caption tokens; pred[:, t] predicts input_ids[:, t]."""
    target = input_ids.masked_fill(attention_mask == 0, -100)
    nll = F.cross_entropy(pred.reshape(-1, pred.size(-1)), target.reshape(-1),
                          ignore_index=-100, reduction="sum")
    return nll, int(attention_mask.sum())


def _with_bos(input_ids, attention_mask=None):
    bos = torch.full((input_ids.size(0), 1), BOS, dtype=torch.long, device=input_ids.device)
    ids = torch.cat([bos, input_ids], dim=1)
    if attention_mask is None:
        return ids, None
    return ids, torch.cat([torch.ones_like(bos, dtype=attention_mask.dtype), attention_mask], dim=1)


# --------------------------------------------------------------------------- LoRA
class LoRAConv1D(nn.Module):
    """LoRA adapter around a GPT-2 Conv1D layer (weight shape [in, out]).

    y = W x + b + (alpha / r) * B A x,   A ~ Kaiming, B = 0  (so training starts from the pretrained model)
    """

    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        d_in, d_out = base.weight.shape
        self.lora_A = nn.Parameter(torch.empty(r, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


class ClipCapLoRAModel(ClipCapModel):
    """Prefix conditioning + frozen GPT-2 with LoRA adapters on every attention and MLP projection."""

    TARGETS = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")

    def __init__(self, gpt2_name="gpt2", prefix_len=10, clip_dim=512, r=8, alpha=16):
        super().__init__(gpt2_name, prefix_len, clip_dim, freeze_gpt2=True)
        self.lora_r, self.lora_alpha = r, alpha
        for block in self.gpt.transformer.h:
            for path in self.TARGETS:
                parent_name, child = path.split(".")
                parent = getattr(block, parent_name)
                setattr(parent, child, LoRAConv1D(getattr(parent, child), r, alpha))

    def param_groups(self, lr_new, lr_adapter):
        lora = [p for n, p in self.named_parameters() if "lora_" in n]
        return [{"params": self.mapper.parameters(), "lr": lr_new}, {"params": lora, "lr": lr_adapter}]


# --------------------------------------------------------------------------- prefix tuning
class ClipPrefixTuningModel(nn.Module):
    """Image-conditioned prefix tuning (Li & Liang 2021) with a frozen GPT-2.

    The CLIP embedding is mapped to k prefix vectors (same MLP as ClipCap), and a
    shared linear layer turns every prefix vector into a key and a value for each of
    the 12 attention layers. GPT-2 attends to these as if they were k earlier tokens
    in every layer, instead of only seeing them at the input layer.
    """

    def __init__(self, gpt2_name="gpt2", prefix_len=10, clip_dim=512):
        super().__init__()
        self.gpt = GPT2LMHeadModel.from_pretrained(gpt2_name)
        for p in self.gpt.parameters():
            p.requires_grad_(False)
        c = self.gpt.config
        self.embed_dim, self.prefix_len = c.n_embd, prefix_len
        self.n_layer, self.n_head = c.n_layer, c.n_head
        self.freeze_gpt2 = True
        self.mapper = MLPMapper(clip_dim, prefix_len, self.embed_dim)
        self.kv_proj = nn.Linear(self.embed_dim, self.n_layer * 2 * self.embed_dim)

    def train(self, mode=True):
        super().train(mode)
        self.gpt.eval()
        return self

    @property
    def device(self):
        return next(self.parameters()).device

    def get_prefix(self, clip_emb):                                   # [B,512] -> [B,k,768]
        return self.mapper(clip_emb).view(-1, self.prefix_len, self.embed_dim)

    def _cache(self, prefix):
        B, k, _ = prefix.shape
        hd = self.embed_dim // self.n_head
        kv = self.kv_proj(torch.tanh(prefix))                         # [B,k,L*2*768]
        kv = kv.view(B, k, self.n_layer, 2, self.n_head, hd).permute(2, 3, 0, 4, 1, 5)  # [L,2,B,H,k,hd]
        return DynamicCache(ddp_cache_data=[(kv[l, 0], kv[l, 1]) for l in range(self.n_layer)])

    def logits(self, prefix, input_ids, attention_mask=None):
        """Logits for [BOS ; tokens]; position t predicts token t."""
        ids, mask = _with_bos(input_ids, attention_mask)
        if mask is None:
            mask = torch.ones_like(ids)
        mask = torch.cat([torch.ones(ids.size(0), self.prefix_len, dtype=mask.dtype, device=mask.device), mask], 1)
        return self.gpt(input_ids=ids, past_key_values=self._cache(prefix), attention_mask=mask).logits

    def loss(self, clip_emb, input_ids, attention_mask):
        logits = self.logits(self.get_prefix(clip_emb), input_ids, attention_mask)
        return _token_loss(logits[:, :-1], input_ids, attention_mask)

    def param_groups(self, lr_new, lr_adapter):
        return [{"params": list(self.mapper.parameters()) + list(self.kv_proj.parameters()), "lr": lr_new}]

    def n_params(self):
        return (sum(p.numel() for p in self.parameters()),
                sum(p.numel() for p in self.parameters() if p.requires_grad))


# --------------------------------------------------------------------------- cross-attention
class ClipCrossAttnModel(nn.Module):
    """GPT-2 with a new cross-attention sub-layer in every block (Vision-Encoder-Decoder style).

    source="pooled": the 512-d CLIP embedding is mapped by the ClipCap MLP to k vectors
                     (same information as prefix conditioning, different injection point).
    source="patch":  the 50 CLIP ViT-B/32 output tokens (CLS + 7x7 patches, 768-d) are used
                     as the memory after LayerNorm + Linear (more spatial detail).
    """

    def __init__(self, gpt2_name="gpt2", source="pooled", n_ctx=10, clip_dim=512, freeze_gpt2=False):
        super().__init__()
        cfg = GPT2Config.from_pretrained(gpt2_name, add_cross_attention=True)
        self.gpt = GPT2LMHeadModel.from_pretrained(gpt2_name, config=cfg)
        self.embed_dim, self.source, self.freeze_gpt2 = cfg.n_embd, source, freeze_gpt2
        if source == "pooled":
            self.prefix_len = n_ctx
            self.mapper = MLPMapper(clip_dim, n_ctx, self.embed_dim)
        elif source == "patch":
            self.prefix_len = None
            self.mapper = nn.Sequential(nn.LayerNorm(self.embed_dim), nn.Linear(self.embed_dim, self.embed_dim))
        else:
            raise ValueError(source)

    @property
    def device(self):
        return next(self.parameters()).device

    def _is_new(self, name):
        return name.startswith("mapper") or "crossattention" in name or "ln_cross_attn" in name

    def get_prefix(self, feats):
        if self.source == "pooled":
            return self.mapper(feats).view(-1, self.prefix_len, self.embed_dim)
        return self.mapper(feats.float())

    def logits(self, memory, input_ids, attention_mask=None):
        ids, mask = _with_bos(input_ids, attention_mask)
        # beam search passes an expanded (non-contiguous) memory; GPT-2's Conv1D needs a contiguous tensor
        return self.gpt(input_ids=ids, attention_mask=mask, encoder_hidden_states=memory.contiguous()).logits

    def loss(self, feats, input_ids, attention_mask):
        logits = self.logits(self.get_prefix(feats), input_ids, attention_mask)
        return _token_loss(logits[:, :-1], input_ids, attention_mask)

    def param_groups(self, lr_new, lr_gpt2):
        new = [p for n, p in self.named_parameters() if self._is_new(n)]
        old = [p for n, p in self.named_parameters() if not self._is_new(n)]
        return [{"params": new, "lr": lr_new}, {"params": old, "lr": lr_gpt2}]

    def n_params(self):
        return (sum(p.numel() for p in self.parameters()),
                sum(p.numel() for p in self.parameters() if p.requires_grad))
