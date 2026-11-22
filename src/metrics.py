"""Caption metrics: corpus BLEU-1..4, diversity, and CLIPScore."""
import math
import re
from collections import Counter

import torch
import torch.nn.functional as F


def tokenize(s: str):
    return re.findall(r"[a-z0-9]+", s.lower())


def _ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def corpus_bleu(hyps, refs_list, max_n=4):
    """Corpus-level BLEU (Papineni et al. 2002) with multiple references per image.

    Returns {"BLEU-1": .., ..., "BLEU-4": ..} on a 0-100 scale.
    """
    match, total = [0] * max_n, [0] * max_n
    hyp_len, ref_len = 0, 0
    for h, refs in zip(hyps, refs_list):
        h = tokenize(h); refs = [tokenize(r) for r in refs]
        hyp_len += len(h)
        ref_len += min((abs(len(r) - len(h)), len(r)) for r in refs)[1]   # closest ref length
        for n in range(1, max_n + 1):
            hc = _ngrams(h, n)
            max_ref = Counter()
            for r in refs:
                max_ref |= _ngrams(r, n)
            match[n - 1] += sum(min(c, max_ref[g]) for g, c in hc.items())
            total[n - 1] += max(len(h) - n + 1, 0)
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    out, log_p = {}, 0.0
    for n in range(1, max_n + 1):
        p = match[n - 1] / total[n - 1] if total[n - 1] else 0.0
        log_p += math.log(p) if p > 0 else -1e9
        out[f"BLEU-{n}"] = 100 * bp * math.exp(log_p / n)
    return out


def diversity(caps):
    toks = [tokenize(c) for c in caps]
    flat = [t for ts in toks for t in ts]
    d = {"avg_len": sum(map(len, toks)) / len(toks),
         "vocab": len(set(flat)),
         "unique_caps_%": 100 * len(set(caps)) / len(caps)}
    for n in (1, 2):
        grams = [g for ts in toks for g in zip(*[ts[i:] for i in range(n)])]
        d[f"distinct-{n}"] = len(set(grams)) / max(len(grams), 1)
    return d


class ClipScorer:
    """CLIPScore (Hessel et al. 2021): 2.5 * max(cos(image, text), 0), reference-free."""

    def __init__(self, name="openai/clip-vit-base-patch32", device="cpu"):
        from transformers import CLIPModel, CLIPTokenizer
        self.model = CLIPModel.from_pretrained(name).to(device).eval()
        self.tok = CLIPTokenizer.from_pretrained(name)
        self.device = device

    @torch.no_grad()
    def text_emb(self, texts, batch_size=128):
        chunks = []
        for i in range(0, len(texts), batch_size):
            inp = self.tok(texts[i:i + batch_size], padding=True, truncation=True,
                           max_length=77, return_tensors="pt").to(self.device)
            out = self.model.get_text_features(**inp)
            if not isinstance(out, torch.Tensor):             # newer transformers return a ModelOutput
                emb = getattr(out, "text_embeds", None)
                out = emb if emb is not None else out.pooler_output
            chunks.append(F.normalize(out.float(), dim=-1).cpu())
        return torch.cat(chunks)

    def score(self, image_emb, texts):
        """Per-pair CLIPScores; image_emb must be L2-normalized CLIP image embeddings."""
        cos = (F.normalize(image_emb.float(), dim=-1) * self.text_emb(texts)).sum(-1)
        return 2.5 * cos.clamp(min=0)
