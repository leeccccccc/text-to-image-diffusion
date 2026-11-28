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


# --------------------------------------------------------------------------- Milestone 3
def caption_metrics(hyps, refs_list, per_image=False):
    """Standard captioning metrics, 0-100 scale.

    BLEU-1..4, ROUGE-L and CIDEr (the CIDEr-D variant used by the COCO server) come from
    pycocoevalcap; METEOR comes from NLTK (WordNet synonyms + stemming, no Java needed) and is
    the mean sentence score, so it is close to but not identical with the official Java METEOR 1.5.
    Captions are lower-cased and reduced to alphanumeric words (the same `tokenize` as BLEU in
    Milestone 2) instead of the PTB tokenizer, which also needs Java. CIDEr's IDF statistics are
    computed over the references of the evaluated images, as in the COCO toolkit.
    """
    from nltk.translate.meteor_score import meteor_score
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    res = {i: [" ".join(tokenize(h)) or "empty"] for i, h in enumerate(hyps)}
    gts = {i: [" ".join(tokenize(r)) for r in refs] for i, refs in enumerate(refs_list)}
    bleu, bleu_img = Bleu(4).compute_score(gts, res, verbose=0)
    rouge, rouge_img = Rouge().compute_score(gts, res)
    cider, cider_img = Cider().compute_score(gts, res)
    met_img = [meteor_score([tokenize(r) for r in refs], tokenize(h)) for h, refs in zip(hyps, refs_list)]
    out = {**{f"BLEU-{n + 1}": 100 * bleu[n] for n in range(4)},
           "METEOR": 100 * sum(met_img) / len(met_img), "ROUGE-L": 100 * rouge, "CIDEr": 100 * cider}
    if per_image:
        import numpy as np
        out["per_image"] = {"BLEU-4": 100 * np.asarray(bleu_img[3]), "METEOR": 100 * np.asarray(met_img),
                            "ROUGE-L": 100 * np.asarray(rouge_img), "CIDEr": 100 * np.asarray(cider_img)}
    return out


def alignment_metrics(scorer, image_emb, hyps, refs_list=None):
    """Image-caption alignment measured with CLIP (no human labels needed).

    CLIPScore     2.5 * max(cos(image, caption), 0)                       (Hessel et al. 2021)
    RefCLIPScore  harmonic mean of CLIPScore and max(max_r cos(caption, ref_r), 0)  (Hessel et al. 2021)
    R@1 / R@5     caption -> image retrieval among all evaluated images: is the caption's own image
                  the most (top-5) CLIP-similar one? Measures whether a caption is *specific* to its image.
    """
    img = F.normalize(image_emb.float(), dim=-1)
    txt = scorer.text_emb(hyps)
    sim = txt @ img.t()                                          # [N_cap, N_img]
    clip_s = 2.5 * sim.diag().clamp(min=0)
    rank = (sim > sim.diag()[:, None]).sum(1)                    # 0 = own image is the best match
    out = {"CLIPScore": clip_s.mean().item(),
           "R@1": 100 * (rank < 1).float().mean().item(), "R@5": 100 * (rank < 5).float().mean().item(),
           "per_image_clip": clip_s, "rank": rank}
    if refs_list is not None:
        flat = [r for refs in refs_list for r in refs]
        ref_emb = scorer.text_emb(flat)
        best, j = [], 0
        for i, refs in enumerate(refs_list):
            best.append((ref_emb[j:j + len(refs)] @ txt[i]).max().clamp(min=0))
            j += len(refs)
        best = torch.stack(best)
        out["RefCLIPScore"] = (2 * clip_s * best / (clip_s + best).clamp(min=1e-8)).mean().item()
    return out
