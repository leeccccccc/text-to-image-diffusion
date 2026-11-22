# text-to-image-diffusion

IE 7615 Deep Learning for AI — Generative Project (Group 5).

| Milestone | Status | Notebook |
|---|---|---|
| 1 — Dataset & image → embedding pipeline | done | [`01_baseline_pipeline.ipynb`](notebooks/01_baseline_pipeline.ipynb) |
| 2 — CLIP + GPT-2 integration, baseline captions, decoding strategies | done | [`02_clip_gpt2_captioning.ipynb`](notebooks/02_clip_gpt2_captioning.ipynb) |

## Milestone 1 — Baseline image → embedding pipeline

[`notebooks/01_baseline_pipeline.ipynb`](notebooks/01_baseline_pipeline.ipynb) builds the data and feature pipeline (no model training yet):

| Step | What it does |
|---|---|
| Dataset | Flickr30k subset ([`nlphuji/flickr30k`](https://huggingface.co/datasets/nlphuji/flickr30k), parquet export), split **by image** using each record's `split` field |
| Cleaning | whitespace normalization, drop empty captions, skip unreadable images, convert non-RGB → RGB; original case & punctuation kept |
| Image → embedding | `CLIPProcessor` (224×224, CLIP normalization) + frozen `openai/clip-vit-base-patch32` image encoder → 512-d L2-normalized vector, one per image |
| Caption → tokens | GPT-2 tokenizer, `pad_token = eos_token`, truncate to 39 tokens + 1 EOS, pad to 40; `attention_mask` = 1 for text + terminating EOS |
| Test runs | 5 test images: image, dataset caption, embedding shape, GPT-2 token IDs |

### Subset

| split | images | image–caption pairs |
|---|---:|---:|
| train | 720 | 3,600 |
| val | 90 | 450 |
| test | 90 | 450 |
| **total** | **900** | **4,500** |

The fixed subset is stored in [`data/split_manifest.csv`](data/split_manifest.csv) (image_id, filename, split) and [`data/captions_clean.csv`](data/captions_clean.csv) (image_id, split, caption_idx, caption). Re-runs reuse these IDs and do not re-sample.

### Results

- [`results/milestone1/baseline_pipeline_test_runs.png`](results/milestone1/baseline_pipeline_test_runs.png) — Baseline Pipeline Test Runs (5 images)
- [`results/milestone1/samples.json`](results/milestone1/samples.json) — full details for the 5 runs (padded token IDs, attention mask, first embedding values)
- [`results/milestone1/run_summary.json`](results/milestone1/run_summary.json) — counts, models, package versions

## Milestone 2 — CLIP prefix conditioning + GPT-2 captioning

[`notebooks/02_clip_gpt2_captioning.ipynb`](notebooks/02_clip_gpt2_captioning.ipynb) trains and evaluates the captioner on the Milestone 1 features.

| Step | What it does |
|---|---|
| Embedding injection | **Prefix conditioning** (ClipCap-style): CLIP embedding [512] → MLP (512→3840→10×768, tanh) → 10 prefix vectors prepended to the GPT-2 word embeddings ([`src/model.py`](src/model.py)) |
| Training | next-token cross-entropy on caption tokens only; AdamW, 15 epochs, best-val checkpoint; two runs: **finetune** (mapper + GPT-2) and **frozen** (mapper only) ([`src/train.py`](src/train.py)) |
| Baseline captions | greedy decoding on 10 evenly spaced test images |
| Decoding strategies | greedy, beam search (k=3, 5), nucleus sampling (p=0.9, T=0.7/1.0), implemented from scratch ([`src/decoding.py`](src/decoding.py)) |
| Metrics | corpus BLEU-1/4, CLIPScore, length, vocabulary, distinct-1/2, % unique ([`src/metrics.py`](src/metrics.py)) |

### Results (90 test images)

| model / decoding | BLEU-4 (5 refs) | BLEU-4 (refs 2–5) | CLIPScore | distinct-2 |
|---|---:|---:|---:|---:|
| finetune, greedy | 15.1 | 13.3 | 0.688 | 0.30 |
| finetune, beam k=5 | **16.5** | **15.0** | **0.696** | 0.29 |
| finetune, nucleus p=0.9 T=0.7 | 13.8 | 12.1 | 0.674 | 0.55 |
| finetune, nucleus p=0.9 T=1.0 | 5.6 | 3.5 | 0.650 | 0.72 |
| frozen, greedy | 15.9 | 13.9 | 0.666 | 0.33 |
| human reference #1 (vs refs 2–5) | — | 14.5 | 0.817 | 0.75 |

The human row can only be scored against the other four references, so the `refs 2–5` column is the fair comparison (notebook section 9). Reference #1 is usually the longest caption (19.0 words vs 12.5 averaged over all five).

Best validation perplexity: finetune 15.7 (epoch 3), frozen 17.7 (epoch 2); both overfit afterwards.

Outputs in [`results/milestone2/`](results/milestone2/): `training_log.txt`, `training_log_{finetune,frozen}.csv`, `step_log_*.csv`, `loss_curve.png`, `baseline_captions.{json,png}`, `decoding_metrics.csv`, `test_captions.csv`, `decoding_samples.json`, `nucleus_diversity.json`, `decoding_comparison.png`, `run_summary.json`.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -r requirements.txt
```

## Run

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_baseline_pipeline.ipynb
cd notebooks && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 02_clip_gpt2_captioning.ipynb
```

Milestone 2 needs the `features/` written by Milestone 1 and takes ~15 min on an RTX 5060 (both training runs + evaluation).

or open the notebook and use *Restart & Run All*. A GPU is used if available but is not required.

- **Official mode** (default, `SMOKE_TEST = False`): enforces 1,000–5,000 pairs and writes `data/`, `features/`, `results/milestone1/`. On a fresh clone the manifest is reused and the ~116 MB of images are re-downloaded automatically.
- **Smoke test** (`SMOKE_TEST = True`, or env `M1_SMOKE_TEST=1`): 5 test images, writes only to `outputs_smoke/`.
- `RUN_EXTERNAL_DEMO = True` (off by default) additionally shows captions from an external pretrained model (`nlpconnect/vit-gpt2-image-captioning`). These are **not** produced by this pipeline.

Generated, git-ignored outputs: `data/images/`, `features/clip_{split}.pt` (`image_ids`, `embeddings [N,512]`), `features/gpt2_tokens_{split}.pt` (`image_ids`, `caption_idx`, `input_ids [M,40]`, `attention_mask [M,40]`). Captions link to embeddings via `image_id`.

## Repository layout

```
notebooks/01_baseline_pipeline.ipynb   Milestone 1 notebook (with outputs)
data/split_manifest.csv                fixed subset (image IDs + split)
data/captions_clean.csv                cleaned captions
results/milestone1/                    test-run figure and JSON summaries
notebooks/02_clip_gpt2_captioning.ipynb Milestone 2 notebook (with outputs)
src/                                   model, training, decoding, metrics
results/milestone2/                    training logs, captions, decoding metrics
requirements.txt                       tested package versions
```
