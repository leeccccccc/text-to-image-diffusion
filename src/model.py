"""CLIP-prefix captioning model (ClipCap-style prefix conditioning).

    CLIP image embedding [512]
        -> MLP mapping network
        -> k prefix vectors [k, 768]  (same space as GPT-2 token embeddings)
        -> prepended to the caption token embeddings
        -> GPT-2 predicts the caption autoregressively

The loss is next-token cross-entropy on caption tokens only (the prefix and
the padding positions are excluded).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel


class MLPMapper(nn.Module):
    def __init__(self, clip_dim: int, prefix_len: int, embed_dim: int):
        super().__init__()
        hidden = prefix_len * embed_dim // 2
        self.net = nn.Sequential(
            nn.Linear(clip_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, prefix_len * embed_dim),
        )

    def forward(self, x):
        return self.net(x)


class ClipCapModel(nn.Module):
    def __init__(self, gpt2_name: str = "gpt2", prefix_len: int = 10,
                 clip_dim: int = 512, freeze_gpt2: bool = False):
        super().__init__()
        self.gpt = GPT2LMHeadModel.from_pretrained(gpt2_name)
        self.embed_dim = self.gpt.config.n_embd          # 768
        self.prefix_len = prefix_len
        self.freeze_gpt2 = freeze_gpt2
        self.mapper = MLPMapper(clip_dim, prefix_len, self.embed_dim)
        if freeze_gpt2:
            for p in self.gpt.parameters():
                p.requires_grad_(False)

    # keep the frozen GPT-2 deterministic (no dropout) while the mapper trains
    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_gpt2:
            self.gpt.eval()
        return self

    @property
    def device(self):
        return next(self.parameters()).device

    def get_prefix(self, clip_emb):                       # [B,512] -> [B,k,768]
        return self.mapper(clip_emb).view(-1, self.prefix_len, self.embed_dim)

    def token_embeds(self, input_ids):
        return self.gpt.transformer.wte(input_ids)

    def logits(self, prefix, input_ids, attention_mask=None):
        """Logits for every position of [prefix ; tokens]."""
        x = torch.cat([prefix, self.token_embeds(input_ids)], dim=1)
        mask = None
        if attention_mask is not None:
            ones = torch.ones(prefix.shape[:2], dtype=attention_mask.dtype, device=attention_mask.device)
            mask = torch.cat([ones, attention_mask], dim=1)
        return self.gpt(inputs_embeds=x, attention_mask=mask).logits

    def loss(self, clip_emb, input_ids, attention_mask):
        """Returns (summed token NLL, number of caption tokens)."""
        prefix = self.get_prefix(clip_emb)
        logits = self.logits(prefix, input_ids, attention_mask)
        k = self.prefix_len
        # position k-1+t predicts caption token t  (the last prefix vector predicts the first word)
        pred = logits[:, k - 1:-1, :]
        target = input_ids.masked_fill(attention_mask == 0, -100)
        nll = F.cross_entropy(pred.reshape(-1, pred.size(-1)), target.reshape(-1),
                              ignore_index=-100, reduction="sum")
        return nll, int(attention_mask.sum())

    def n_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
