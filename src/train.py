"""Training loop with per-step and per-epoch logging."""
import math
import time

import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from .data import CaptionPairs


@torch.no_grad()
def evaluate_loss(model, split_data, batch_size=64):
    model.eval()
    dl = DataLoader(CaptionPairs(split_data), batch_size=batch_size, shuffle=False)
    tot_nll, tot_tok = 0.0, 0
    for emb, ids, mask in dl:
        nll, n = model.loss(emb.to(model.device), ids.to(model.device), mask.to(model.device))
        tot_nll += nll.item(); tot_tok += n
    return tot_nll / tot_tok


def train(model, train_data, val_data, *, epochs, batch_size, lr_mapper, lr_gpt2,
          warmup_frac, ckpt_path, seed=42, log_every=10, log=print):
    """Trains `model`, keeps the checkpoint with the lowest val loss.

    Returns (epoch_log, step_log) as lists of dicts.
    """
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(CaptionPairs(train_data), batch_size=batch_size, shuffle=True, generator=g)

    groups = [{"params": model.mapper.parameters(), "lr": lr_mapper}]
    if not model.freeze_gpt2:
        groups.append({"params": model.gpt.parameters(), "lr": lr_gpt2})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    total_steps = epochs * len(dl)
    sched = get_linear_schedule_with_warmup(opt, int(warmup_frac * total_steps), total_steps)

    epoch_log, step_log = [], []
    best_val, step = float("inf"), 0
    val0 = evaluate_loss(model, val_data)
    epoch_log.append({"epoch": 0, "train_loss": float("nan"), "val_loss": val0,
                      "val_ppl": math.exp(val0), "lr_mapper": 0.0, "time_s": 0.0, "best": False})
    log(f"epoch  0 | val loss {val0:.4f} | val ppl {math.exp(val0):8.2f}  (before training)")

    for ep in range(1, epochs + 1):
        model.train()
        t0, ep_nll, ep_tok = time.time(), 0.0, 0
        for emb, ids, mask in dl:
            emb, ids, mask = emb.to(model.device), ids.to(model.device), mask.to(model.device)
            nll, n = model.loss(emb, ids, mask)
            loss = nll / n
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); step += 1
            ep_nll += nll.item(); ep_tok += n
            if step % log_every == 0:
                step_log.append({"step": step, "epoch": ep, "train_loss": loss.item(),
                                 "lr_mapper": sched.get_last_lr()[0]})
        tr = ep_nll / ep_tok
        va = evaluate_loss(model, val_data)
        is_best = va < best_val
        if is_best:
            best_val = va
            torch.save({k: v for k, v in model.state_dict().items()}, ckpt_path)
        dt = time.time() - t0
        epoch_log.append({"epoch": ep, "train_loss": tr, "val_loss": va, "val_ppl": math.exp(va),
                          "lr_mapper": sched.get_last_lr()[0], "time_s": dt, "best": is_best})
        log(f"epoch {ep:2d} | train loss {tr:.4f} | val loss {va:.4f} | val ppl {math.exp(va):6.2f} "
            f"| {dt:5.1f}s{'  *best' if is_best else ''}")
    return epoch_log, step_log
