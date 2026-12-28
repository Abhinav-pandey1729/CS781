"""
make_dev_refs.py -- build a local held-out split for Phase-1 evaluation.

The official reference continuations are private, so we construct our own:
take documents from the training corpus, use the first 512 words as the prompt
and the next 128 words as the reference continuation.

    python scripts/make_dev_refs.py --data-dir prepared/val --out dev/ --n 100

The directory must be the validation output of split_corpus.py, so references
are not silently drawn from model/tokenizer training documents.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data import iter_local_corpus  # noqa: E402
from src.corpus import document_hash  # noqa: E402


def sample_references(texts, n, seed):
    """Seeded reservoir sample of unique, sufficiently long held-out documents."""
    if n <= 0:
        raise ValueError("n must be positive")
    rng = random.Random(seed)
    selected, seen = [], set()
    count = 0
    for text in texts:
        words = text.split()
        if len(words) < 640:
            continue
        digest = document_hash(text)
        if digest in seen:
            continue
        seen.add(digest)
        count += 1
        entry = (digest, " ".join(words[:512]), " ".join(words[512:640]))
        if len(selected) < n:
            selected.append(entry)
        else:
            j = rng.randrange(count)
            if j < n:
                selected[j] = entry
    if not selected:
        raise ValueError("No validation documents contain at least 640 words")
    prompts = {digest: {"text": prompt} for digest, prompt, _ in selected}
    refs = {digest: {"text": reference} for digest, _, reference in selected}
    return prompts, refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    manifest_path = data_dir.parent / "split_manifest.json"
    if data_dir.name != "val" or not manifest_path.is_file():
        ap.error("--data-dir must be the val/ directory created by split_corpus.py")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = [name.removesuffix("l") if name.endswith(".jsonl") else name
               for name in manifest["sources"]]
    prompts, refs = sample_references(iter_local_corpus(str(data_dir), sources), args.n, args.seed)
    os.makedirs(args.out, exist_ok=False)

    with open(os.path.join(args.out, "prompts.json"), "w", encoding="utf-8") as f:
        json.dump(prompts, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "refs.json"), "w", encoding="utf-8") as f:
        json.dump(refs, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "dev_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"validation_dir": str(data_dir), "seed": args.seed,
                   "requested": args.n, "selected": len(prompts),
                   "document_hashes": list(prompts), "split_manifest": manifest}, f, indent=2)
    print(f"wrote {len(prompts)} prompts + refs to {args.out}")


if __name__ == "__main__":
    main()
