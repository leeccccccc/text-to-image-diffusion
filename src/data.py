"""Load the Milestone 1 features (CLIP image embeddings + GPT-2 caption tokens)."""
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset


def load_split(feat_dir: Path, split: str) -> dict:
    """Join caption tokens to their image embedding via image_id."""
    clip = torch.load(Path(feat_dir) / f"clip_{split}.pt")
    tok = torch.load(Path(feat_dir) / f"gpt2_tokens_{split}.pt")
    row_of = {iid: i for i, iid in enumerate(clip["image_ids"])}
    return {
        "image_ids": list(clip["image_ids"]),          # one per image
        "embeddings": clip["embeddings"].float(),       # [N_img, 512], L2-normalized
        "cap_emb_idx": torch.tensor([row_of[i] for i in tok["image_ids"]]),  # [N_cap]
        "input_ids": tok["input_ids"],                  # [N_cap, 40]
        "attention_mask": tok["attention_mask"],        # [N_cap, 40]
    }


class CaptionPairs(Dataset):
    """One item per (image, caption) pair."""

    def __init__(self, split_data: dict):
        self.d = split_data

    def __len__(self):
        return len(self.d["cap_emb_idx"])

    def __getitem__(self, i):
        return (self.d["embeddings"][self.d["cap_emb_idx"][i]],
                self.d["input_ids"][i],
                self.d["attention_mask"][i])


def load_references(captions_csv: Path, split: str) -> dict:
    """image_id (str) -> list of reference captions."""
    df = pd.read_csv(captions_csv, dtype={"image_id": str})
    df = df[df.split == split].sort_values(["image_id", "caption_idx"])
    return df.groupby("image_id").caption.apply(list).to_dict()
