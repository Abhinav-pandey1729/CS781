# Submissions

This is where your four (or more) Phase-1 Codabench submissions go.

Each submission is a zip containing **only** `prediction.json` at the archive
root:

```
submission_1_dense.zip
└── prediction.json
```

## Naming

Keep one zip per architecture so the "different architecture per submission"
rule is easy to audit:

```
submission_1_dense.zip
submission_2_encdec.zip
submission_3_linear.zip
submission_4_hybrid.zip
submission_5_<variant>.zip     # any extra experiments
```

## ⚠️ `_placeholder_smoke/`

Everything inside `_placeholder_smoke/` was produced by
`scripts/smoke_test.py` on **synthetic random-word data**. It exists only to
prove the pipeline runs end-to-end. It is **not** a valid submission and must
**not** be uploaded to Codabench. Delete that folder once you generate real
predictions from your trained models.

## Generating real submissions

```bash
# 1. train each architecture (see ../README.md)
# 2. generate predictions from the best checkpoint
python -m src.generate --ckpt runs/dense/best.pt --tokenizer tokenizer.json \
    --test "/path/Phase1- Test.json" --out submissions/pred_dense.json
# 3. package and validate
python -m src.submission package --prediction submissions/pred_dense.json \
    --out submissions/submission_1_dense.zip
python -m src.submission validate --zip submissions/submission_1_dense.zip \
    --test "/path/Phase1- Test.json"
```
