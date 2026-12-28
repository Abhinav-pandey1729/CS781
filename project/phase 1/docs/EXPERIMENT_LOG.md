# Phase 1 — Experiment Log

Record every run here. The report and viva depend on this. One row per run.

## Run table

| # | Arch | Params | Data sources / mix | Tokens | Context | LR / sched | Decoding | Val ppl | BERTScore F1 | ROUGE-L | BLEU-4 | Notes |
|---|------|--------|--------------------|--------|---------|------------|----------|---------|--------------|---------|--------|-------|
| 1 | dense | | all 4 | | 512 | | t=0.8 p=0.9 k=50 | | | | | |
| 2 | encdec | | all 4 | | 512 | | t=0.8 p=0.9 k=50 | | | | | |
| 3 | linear | | all 4 | | 512 | | t=0.8 p=0.9 k=50 | | | | | |
| 4 | hybrid | | all 4 | | 512 | | t=0.8 p=0.9 k=50 | | | | | |

Add further rows for tokenizer, data-mixing, context-length and decoding sweeps.

## Required experimental scope (brief §7.4)

For each of these, note what you changed and what happened:

- **Tokenizer**: BPE vocab size, tokenization efficiency (tokens/word on legal text)
- **Data selection / mixing**: Acts vs High Courts vs Supreme Court vs Tribunals, ratios
- **Architecture**: the 4 designs above and why they differ
- **Context length**: e.g. 256 / 512 / 1024 / 2048 — effect on long-range dependencies
- **Training strategy**: LR schedule, warmup, batch size, grad accumulation, duration
- **Regularization**: dropout, weight decay
- **Validation strategy**: how the dev split was built, checkpoint selection, early stopping
- **Generation / decoding**: temperature, top-p, top-k, repetition penalty
- **Checkpoint selection**: val-perplexity vs generation quality
- **Compression**: knowledge distillation of the best model (optional but encouraged)

## Observations

Write, in your own words:

1. Which architecture gave the best validation perplexity and why you think so.
2. Whether lower perplexity correlated with better BERTScore — and any cases where it did not.
3. Which data source (or mix) helped most, with evidence.
4. What failed and why (e.g. a config that diverged, decoding that repeated).
5. What you would try next with more compute.

> Analysis and conclusions must be your own (brief rule 17.5).
