"""Make a streaming, document-disjoint train/validation split before tokenization."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.corpus import corpus_files, document_hash, is_validation, iter_json_records, record_text


def split_corpus(data_dir, out, val_fraction, seed, sources=None):
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be strictly between 0 and 1")
    paths = corpus_files(data_dir, sources)
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": 1, "seed": seed, "val_fraction": val_fraction,
        "assignment": "sha256(seed:sha256(whitespace-normalized-text)), first 64 bits",
        "duplicates": "Identical normalized text shares a split; duplicates within a split are retained.",
        "sources": {},
    }
    # Publish only after both splits are nonempty and all files have been parsed.
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        root = Path(temporary) / "split"
        (root / "train").mkdir(parents=True)
        (root / "val").mkdir()
        for path in paths:
            name = path.stem + ".jsonl"
            counts = {"train": 0, "val": 0, "empty": 0}
            with (root / "train" / name).open("w", encoding="utf-8") as train, \
                 (root / "val" / name).open("w", encoding="utf-8") as val:
                for key, record in iter_json_records(path):
                    text = record_text(record)
                    if not text.strip():
                        counts["empty"] += 1
                        continue
                    split = "val" if is_validation(text, val_fraction, seed) else "train"
                    row = {"id": key, "text": text, "document_hash": document_hash(text)}
                    target = val if split == "val" else train
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[split] += 1
            manifest["sources"][path.name] = counts
        for split in ("train", "val"):
            if not sum(c[split] for c in manifest["sources"].values()):
                raise ValueError(f"The {split} split is empty; supply more documents or revise your split")
        (root / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        root.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--val-fraction", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--sources", nargs="+", help="Explicit subset of official train_*.json names")
    args = parser.parse_args()
    print(json.dumps(split_corpus(args.data_dir, args.out, args.val_fraction, args.seed, args.sources), indent=2))


if __name__ == "__main__":
    main()
