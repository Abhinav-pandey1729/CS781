"""
submission.py -- Package and validate Phase 1 submissions.

Codabench expects:

    submission.zip
    └── prediction.json          (directly at the archive root)

This module builds that archive and validates it against the official test
file (all IDs present, no unknown IDs, correct value shape).

CLI:
    python -m src.submission package --prediction p.json --out submission.zip
    python -m src.submission validate --zip submission.zip --test "Phase1- Test.json"
"""

from __future__ import annotations

import argparse
import json
import os
import zipfile


def package(prediction_path: str, out_zip: str) -> str:
    """Zip prediction.json at the archive root (no folder wrapper)."""
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(prediction_path, arcname="prediction.json")
    return out_zip


def validate(prediction: dict, test_ids, strict: bool = True) -> dict:
    """Return a report dict; raise on hard errors when strict."""
    errors, warnings = [], []
    pred_ids = set(map(str, prediction.keys()))
    expected = set(map(str, test_ids))

    missing = expected - pred_ids
    extra = pred_ids - expected
    if missing:
        errors.append(f"{len(missing)} test IDs missing (e.g. {sorted(missing)[:5]})")
    if extra:
        errors.append(f"{len(extra)} unknown IDs present (e.g. {sorted(extra)[:5]})")

    empty = 0
    wrong_type = 0
    too_long = 0
    for k, v in prediction.items():
        if not isinstance(v, dict) or "text" not in v:
            wrong_type += 1
            continue
        txt = v["text"]
        if not isinstance(txt, str):
            wrong_type += 1
            continue
        if not txt.strip():
            empty += 1
        if len(txt.split()) > 128:
            too_long += 1
    if wrong_type:
        errors.append(f"{wrong_type} entries are not of the form {{'text': str}}")
    if empty:
        warnings.append(f"{empty} empty continuations")
    if too_long:
        warnings.append(f"{too_long} continuations exceed 128 words (Codabench may truncate)")

    report = {"n_pred": len(pred_ids), "n_expected": len(expected),
              "missing": len(missing), "extra": len(extra),
              "errors": errors, "warnings": warnings}
    if strict and errors:
        raise SystemExit("VALIDATION FAILED:\n  - " + "\n  - ".join(errors))
    return report


def validate_zip(zip_path: str, test_path: str) -> dict:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        if names != ["prediction.json"]:
            raise SystemExit(f"Archive must contain ONLY prediction.json at root, found: {names}")
        prediction = json.loads(z.read("prediction.json").decode("utf-8"))
    with open(test_path, "r", encoding="utf-8") as f:
        test = json.load(f)
    return validate(prediction, list(test.keys()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("package")
    p.add_argument("--prediction", required=True)
    p.add_argument("--out", required=True)

    v = sub.add_parser("validate")
    v.add_argument("--zip", required=True)
    v.add_argument("--test", required=True)
    args = ap.parse_args()

    if args.cmd == "package":
        print("wrote", package(args.prediction, args.out))
    else:
        rep = validate_zip(args.zip, args.test)
        print(json.dumps(rep, indent=2))
        if rep["errors"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
