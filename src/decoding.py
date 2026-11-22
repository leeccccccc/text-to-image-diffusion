"""Decoding strategies, implemented from scratch on top of the prefix model.

Every step re-runs GPT-2 on [prefix ; generated tokens] (no KV cache). Captions
are short (<= 30 tokens), so this stays fast and keeps the code transparent.
"""
import torch
import torch.nn.functional as F

EOS = 50256  # GPT-2 <|endoftext|>


@torch.no_grad()
def _next_logits(model, prefix, tokens):
    return model.logits(prefix, tokens)[:, -1, :].float()


@torch.no_grad()
def greedy(model, clip_emb, max_len=30):
    """Pick the arg-max token at every step. Batched over images."""
    prefix = model.get_prefix(clip_emb.to(model.device))
    B = prefix.size(0)
    tokens = torch.empty(B, 0, dtype=torch.long, device=prefix.device)
    done = torch.zeros(B, dtype=torch.bool, device=prefix.device)
    for _ in range(max_len):
        nxt = _next_logits(model, prefix, tokens).argmax(-1)
        nxt = nxt.masked_fill(done, EOS)
        tokens = torch.cat([tokens, nxt[:, None]], dim=1)
        done |= nxt == EOS
        if done.all():
            break
    return [_strip(t) for t in tokens.tolist()]


@torch.no_grad()
def nucleus(model, clip_emb, top_p=0.9, temperature=1.0, max_len=30, generator=None):
    """Top-p sampling: sample from the smallest token set whose probability mass >= top_p."""
    prefix = model.get_prefix(clip_emb.to(model.device))
    B = prefix.size(0)
    tokens = torch.empty(B, 0, dtype=torch.long, device=prefix.device)
    done = torch.zeros(B, dtype=torch.bool, device=prefix.device)
    for _ in range(max_len):
        probs = F.softmax(_next_logits(model, prefix, tokens) / temperature, dim=-1)
        sp, si = probs.sort(dim=-1, descending=True)
        cum = sp.cumsum(-1)
        sp[(cum - sp) > top_p] = 0.0          # keep tokens until the mass first reaches top_p
        sp /= sp.sum(-1, keepdim=True)
        pick = torch.multinomial(sp, 1, generator=generator)
        nxt = si.gather(-1, pick).squeeze(-1).masked_fill(done, EOS)
        tokens = torch.cat([tokens, nxt[:, None]], dim=1)
        done |= nxt == EOS
        if done.all():
            break
    return [_strip(t) for t in tokens.tolist()]


@torch.no_grad()
def beam_search(model, clip_emb, beam_size=3, max_len=30, length_penalty=1.0):
    """Beam search for one image at a time.

    Finished hypotheses are ranked by  sum(log p) / len ** length_penalty
    (len counts the EOS token), so longer captions are not unfairly penalised.
    """
    out = []
    for e in clip_emb:
        prefix1 = model.get_prefix(e[None].to(model.device))
        beams = [([], 0.0)]                    # (tokens, summed log-prob)
        finished = []
        for _ in range(max_len):
            toks = torch.tensor([b[0] for b in beams], dtype=torch.long, device=prefix1.device)
            if toks.numel() == 0:
                toks = toks.view(len(beams), 0)
            prefix = prefix1.expand(len(beams), -1, -1)
            logp = F.log_softmax(_next_logits(model, prefix, toks), dim=-1)
            scores = torch.tensor([b[1] for b in beams], device=logp.device)[:, None] + logp
            top_s, top_i = scores.view(-1).topk(2 * beam_size)
            V = logp.size(-1)
            new_beams = []
            for s, i in zip(top_s.tolist(), top_i.tolist()):
                b, t = divmod(i, V)
                seq = beams[b][0] + [t]
                if t == EOS:
                    finished.append((seq[:-1], s / len(seq) ** length_penalty))
                else:
                    new_beams.append((seq, s))
                if len(new_beams) == beam_size:
                    break
            beams = new_beams
            if len(finished) >= beam_size:
                break
        if not finished:                       # hit max_len: fall back to the open beams
            finished = [(b[0], b[1] / (len(b[0]) + 1) ** length_penalty) for b in beams]
        out.append(max(finished, key=lambda x: x[1])[0])
    return out


def _strip(tokens):
    return tokens[: tokens.index(EOS)] if EOS in tokens else tokens


def generate(model, clip_emb, strategy, tokenizer, batch_size=32, seed=0, **kw):
    """Decode a batch of CLIP embeddings to caption strings."""
    model.eval()
    gen = torch.Generator(device=model.device).manual_seed(seed)
    caps = []
    for i in range(0, len(clip_emb), batch_size):
        e = clip_emb[i:i + batch_size]
        if strategy == "greedy":
            toks = greedy(model, e, **kw)
        elif strategy == "beam":
            toks = beam_search(model, e, **kw)
        elif strategy == "nucleus":
            toks = nucleus(model, e, generator=gen, **kw)
        else:
            raise ValueError(strategy)
        caps += [tokenizer.decode(t).strip() for t in toks]
    return caps
