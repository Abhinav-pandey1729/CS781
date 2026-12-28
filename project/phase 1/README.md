# CS781 Capstone — Phase 1: Legal Language Model Pretraining

Self-hosted legal language foundation model, trained **from scratch** on the
official Phase-1 corpus. This directory is the full pipeline: tokenizer →
training → generation → submission packaging → local evaluation.

> **Academic-integrity note.** The brief (rule 17.5) forbids using an LLM to
> write the model architecture, tune hyperparameters, or draw conclusions.
> This scaffold was generated as tooling. **Review, understand, and own every
> line before you submit it**, and complete the LLM declaration in
> `docs/LLM_DECLARATION.md`. If any part does not reflect your own work, remove it.

## What the brief requires (Phase 1)

| Item | Requirement |
|---|---|
| Foundation model | 50M–300M parameters, trained from scratch |
| Corpus | Only the four official training sources (Acts, High Courts, Supreme Court, Tribunals) |
| Forbidden | Any pretrained LM/weights, external legal corpora, commercial APIs |
| Architectures | Explore **at least 4 substantially different** architectures (not just hyperparameters) |
| Submissions | **Minimum 4** Codabench submissions (each from a different architecture) |
| Deliverable | `prediction.json` (128-word continuation per test prompt), zipped as `submission.zip` |
| Metrics | BERTScore F1 (primary); ROUGE-L F1, BLEU-4 (secondary) |

## The four architectures (`src/llm_core.py`)

All four are decoder-style legal LMs but differ **architecturally** — in
attention topology and sequence-mixing mechanism — so they satisfy the "not
just hyperparameters" rule.

| # | `arch` | Description | Key difference |
|---|---|---|---|
| 1 | `dense` | Decoder-only Transformer, Pre-RMSNorm + RoPE + SwiGLU | Standard full causal attention |
| 2 | `encdec` | Bidirectional encoder + causal cross-attending decoder | Encoder–decoder attention topology |
| 3 | `linear` | Decoder-only with kernelised linear attention (elu+1) | O(n) causal sequence mixing instead of O(n²) |
| 4 | `hybrid` | Alternating depthwise causal conv blocks + full attention | Local convolution / global attention mixing |

Shared primitives: `RMSNorm`, RoPE, `SwiGLU`. Weight tying on the embedding /
LM head. Configs live in `configs/*.yaml`.

## Setup

```bash
pip install -r requirements.txt
# authenticate for the gated dataset
huggingface-cli login          # or: export HF_TOKEN=hf_...
```

Dataset (gated — accept the access request first):
<https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone>

## Pipeline

### 1. Train a model

```bash
# local json corpus (recommended on Kaggle/Colab)
python -m src.train --config configs/dense.yaml --source local \
    --data-dir /path/to/Phase_1_Pretraining/Train \
    --tokenizer tokenizer.json --out runs/dense

# or stream from the Hub
python -m src.train --config configs/dense.yaml --source hf --out runs/dense
```

If `tokenizer.json` does not exist it is trained first from the same corpus.
Checkpoints (`best.pt`, `last.pt`), validation perplexity and `train_meta.json`
are written to `--out`.

Quick pipeline check before burning GPU hours:

```bash
python scripts/smoke_test.py     # trains all 4 archs on synthetic data + packages 4 zips
```

### 2. Generate predictions

```bash
python -m src.generate --ckpt runs/dense/best.pt --tokenizer tokenizer.json \
    --test "/path/Phase1- Test.json" \
    --out submissions/submission_1_dense/prediction.json \
    --max-new-tokens 256 --temperature 0.8 --top-p 0.9 --top-k 50 --repetition-penalty 1.1
```

`--max-new-tokens` controls raw generation length; output is always truncated to
the first **128 words** and contains only the continuation (no prompt).

### 3. Package and validate

```bash
python -m src.submission package \
    --prediction submissions/submission_1_dense/prediction.json \
    --out submissions/submission_1_dense.zip

python -m src.submission validate \
    --zip submissions/submission_1_dense.zip \
    --test "/path/Phase1- Test.json"
```

The archive must contain **only** `prediction.json` at its root. The validator
checks that all official IDs are present, no unknown IDs exist, and every value
is `{"text": <string>}`.

### 4. Local evaluation

Build a held-out split from training data (the official references are private),
generate continuations, then score:

```bash
python scripts/make_dev_refs.py --data-dir /path/Train --out dev/ --n 100
python -m src.generate --ckpt runs/dense/best.pt --test dev/prompts.json \
    --out dev/pred_dense.json
python -m src.evaluate --prediction dev/pred_dense.json --references dev/refs.json
```

## Submission checklist

- [ ] `prediction.json` named exactly, zipped, at archive root, no extra folder
- [ ] Every official test ID present; no unknown IDs
- [ ] Each continuation ≤ 128 words, continuation only (no prompt echo)
- [ ] ≥ 4 submissions, each from a **different** architecture
- [ ] Best checkpoint chosen by validation perplexity, not the last step
- [ ] Experiments recorded in `docs/EXPERIMENT_LOG.md`

## Layout

```
phase1/
├── configs/            # one YAML per architecture
├── src/
│   ├── llm_core.py     # the 4 architectures + shared primitives
│   ├── data.py         # tokenizer training, corpus packing, splits
│   ├── train.py        # training loop, checkpointing, val perplexity
│   ├── generate.py     # 128-word continuation generation
│   ├── submission.py   # zip packaging + validator
│   └── evaluate.py     # BERTScore / ROUGE-L / BLEU-4
├── scripts/
│   ├── smoke_test.py   # end-to-end synthetic pipeline test
│   └── make_dev_refs.py
├── docs/
│   ├── EXPERIMENT_LOG.md
│   └── LLM_DECLARATION.md
└── submissions/        # generated prediction.json + submission.zip
```
