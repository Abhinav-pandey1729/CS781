# CS781 Capstone — In-House Legal Intelligence System

A self-hosted legal NLP stack for Indian court judgments: a compact legal language model trained
from scratch, and six downstream legal tasks built on top of that checkpoint.

**Course:** CS781 Capstone Project, IIT Kanpur · **Author:** Abhinav Kumar Pandey (230040) ·
**Contact:** abhikp23@iitk.ac.in

## Why

Law firms and judicial registries cannot send client material to third-party, API-gated language
models: privileged communication, confidentiality obligations and data-sovereignty rules all
forbid it. This project asks how far a model that a chamber can train and run on its own hardware
can get on the seven tasks defined by the [IL-TUR benchmark](https://exploration-lab.github.io/IL-TUR/).

The foundation model is a 12-layer, 768-dimensional decoder-only Transformer (~110M parameters,
inside the mandated 50M–300M band) with a purpose-trained 32k byte-level BPE vocabulary, pretrained
on a 400M-token mixture of High Court judgments (0.56), tribunal decisions (0.34), Supreme Court
judgments (0.07) and statutory Acts (0.03).

## Results

Official Codabench scores, one row per phase. These are leaderboard numbers against private
reference sets; the "local dev" column is the best score on a held-out split this project
controls, and the two are **not** directly comparable.

| Phase | Task | Primary metric | Local dev | Codabench |
|:-----:|------|----------------|:---------:|:---------:|
| 1 | Legal LM pretraining | BERTScore F1 | — | **0.7697** |
| 2 | Legal NER (L-NER) | Strict Macro-F1 | — | **0.1859** |
| 3 | Rhetorical role prediction | Macro-F1 | 0.34 | **0.3954** |
| 4 | Court judgment prediction | Macro-F1 | 0.7099 | **0.7419** |
| 5 | Statute identification | Macro-F1 | 0.3739 | **0.3976** |
| 6 | Abstractive summarisation | BERTScore F1 | — | **0.8074** |
| 7 | Prior-case retrieval | Micro-F1@7 | — | **0.3828** |

Phase-6 numbers are the best of six packaged variants (range 0.7502–0.8074). Leaderboard
screenshots for every phase are in `phase-1.jpg` … `phase-7.jpg`.

## Repository layout

```
phase 1/    Foundation model: configs, four-architecture suite, tokenizer, pretraining scripts
phase 2/    Legal NER — 25 BIO tags, character-offset reconstruction (9 submission variants)
phase 3/    Rhetorical role prediction — sentence-level, 13 classes (10 variants)
phase 4/    Court judgment prediction — binary (13 variants)
phase 5/    Statute identification — 100 statutes, multi-label set output (4 variants)
phase 6/    Abstractive summarisation — 6 packaged variants
phase 7/    Prior-case retrieval — BM25, dense, and hybrid reciprocal-rank fusion
report/     Final report: LaTeX source (main.tex + sections/) and the compiled PDF
Main_project_CS781.ipynb    Working notebook: every run, with recorded outputs
```

Each `phase N/` folder holds the code or packaged predictions that produced the score reported for
that phase. `phase 1/` is the only folder with a full training stack (`configs/`, `src/`,
`scripts/`, `docs/`, `requirements.txt`).

## Findings

- **Rhetorical roles (Phase 3).** A BiLSTM over sentence embeddings, plus hand-crafted legal cue
  features, beats a plain sentence classifier — 0.30 → 0.34 dev Macro-F1. Aggressive focal-loss
  re-weighting (5.5×) collapsed the macro average to 0.16: it destroys the head of the
  distribution without recovering classes that have no development support at all.
- **Judgment prediction (Phase 4).** Reading the document *tail*, where the operative decree sits,
  matters more than reading more of the document. Subword 1–3-gram TF-IDF with a linear SVM plus a
  tail-scoped verdict prior reached 0.7099; scaling encoder context from 512 to 2048 tokens did not
  help, because the added tokens were procedural history rather than reasoning.
- **Statute identification (Phase 5).** Sublinear TF-IDF with balanced one-vs-rest linear models is
  a strong multi-label baseline (0.3739 Macro / 0.4729 Micro). The macro–micro gap is the long tail
  expressed as a number.
- **Retrieval (Phase 7).** Hybrid BM25 + dense with reciprocal rank fusion outperformed either
  retriever alone.

## Known limitations

Documented in the report (§7) rather than glossed over:

- Externally pretrained encoders (`legal-bert`, `InLegalBERT`, `distilroberta`, `longformer`,
  `sentence-transformers`) appear in exploratory branches of Phases 3, 4 and 7, whereas the
  protocol requires every downstream phase to start from the Phase-1 checkpoint.
- The compulsory **LoRMA** and **knowledge-distillation** experiments are not implemented.
- **Phase 5** holds 4 packaged variants against a floor of 6.
- No per-statute threshold calibration in Phase 5; this is the most obvious missing piece.
- Phases 1, 2, 6 and 7 have no local held-out score — reporting a fabricated one would be worse
  than reporting none.

## Building the report

```bash
cd report
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex   # second pass for references and layout
```

Requires a standard TeX Live install (`article`, `booktabs`, `geometry`, `hyperref`, `microtype`).
The compiled result is `report/CS781-CP-Abhinav-Pandey-230040-report.pdf`.

## Data and attribution

All datasets come from the IL-TUR benchmark suite (`Exploration-Lab/CS-781-Capstone`), specifically
the L-NER corpus, the Corporate Law / IT Act rhetorical-role corpus, ILDC for judgment prediction,
the statute-identification corpus, IN-Abs for summarisation, and the prior-case-retrieval pool.
Method references (LoRA/LoRMA/rsLoRA, distillation, RoFormer, BM25, RRF, IL-TUR) are cited in the
report's bibliography. No client or otherwise confidential material was used at any point.
