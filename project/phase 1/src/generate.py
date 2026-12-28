"""
generate.py -- Produce prediction.json for Phase 1.

Loads a trained checkpoint, reads the official test prompts, generates a
continuation for each, truncates to the first 128 words, and writes
prediction.json.

Example:
    python -m src.generate --ckpt runs/dense/best.pt --tokenizer tokenizer.json \
        --test "/path/Phase1- Test.json" --out submissions/submission_1/prediction.json \
        --max-new-tokens 256 --temperature 0.8 --top-p 0.9 --top-k 50 \
        --repetition-penalty 1.1
"""

from __future__ import annotations

import argparse
import json
import os
import re

import torch

from .llm_core import ModelConfig, build_model
from .data import load_tokenizer, load_test_prompts
from .train import get_device

WORD_RE = re.compile(r"\S+")


def truncate_words(text: str, n: int = 128) -> str:
    """Return the first n whitespace-delimited words, preserving the rest as-is."""
    parts = text.split()
    if len(parts) <= n:
        return text.strip()
    return " ".join(parts[:n])


def load_model(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def generate_one(model, tok, prompt: str, device, max_new_tokens: int,
                 temperature: float, top_p: float, top_k: int,
                 repetition_penalty: float, block_size: int) -> str:
    ids = tok.encode(prompt).ids
    ids = ids[-(block_size - max_new_tokens):] if len(ids) > block_size - max_new_tokens else ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    eos_id = tok.token_to_id("<|endoftext|>")
    generated = []
    for _ in range(max_new_tokens):
        x_cond = x[:, -block_size:]
        logits, _ = model(x_cond)
        logits = logits[:, -1, :] / max(1e-6, temperature)

        if repetition_penalty and repetition_penalty != 1.0 and generated:
            for t in set(generated):
                if logits[0, t] > 0:
                    logits[0, t] /= repetition_penalty
                else:
                    logits[0, t] *= repetition_penalty

        if top_k and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        if top_p and 0 < top_p < 1.0:
            s_logits, s_idx = torch.sort(logits, descending=True)
            probs = torch.softmax(s_logits, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            mask = cum - probs > top_p
            s_logits[mask] = -float("inf")
            logits = torch.full_like(logits, -float("inf")).scatter(1, s_idx, s_logits)

        probs = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        if eos_id is not None and nxt.item() == eos_id:
            break
        generated.append(nxt.item())
        x = torch.cat([x, nxt], dim=1)

    cont = tok.decode(generated, skip_special_tokens=True)
    return truncate_words(cont, 128)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--limit", type=int, default=None, help="only first N prompts (smoke test)")
    args = ap.parse_args()

    device = get_device(args.device)
    model, cfg = load_model(args.ckpt, device)
    tok = load_tokenizer(args.tokenizer)
    prompts = load_test_prompts(args.test)
    print(f"[gen] {len(prompts)} prompts, arch={cfg.arch}, device={device}")

    preds = {}
    for i, (pid, prompt) in enumerate(prompts.items()):
        if args.limit and i >= args.limit:
            break
        cont = generate_one(model, tok, prompt, device, args.max_new_tokens,
                            args.temperature, args.top_p, args.top_k,
                            args.repetition_penalty, cfg.block_size)
        preds[pid] = {"text": cont}
        if i % 10 == 0:
            print(f"[gen] {i}/{len(prompts)} id={pid} words={len(cont.split())}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, indent=2)
    print(f"[gen] wrote {len(preds)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
