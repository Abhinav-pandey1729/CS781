"""
train.py -- Phase 1 training driver.

Trains one of the four architectures from scratch on the legal corpus.

Example (local json corpus):
    python -m src.train --config configs/dense.yaml --source local \
        --data-dir /path/to/Phase_1_Pretraining/Train \
        --tokenizer tokenizer.json --out runs/dense

If --tokenizer does not exist it is trained from the same corpus first.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from .llm_core import ModelConfig, build_model, count_parameters
from .data import (load_tokenizer, train_bpe_tokenizer, iter_local_corpus,
                   iter_hf_corpus, encode_texts, make_train_val_split, BlockDataset)


def load_config(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, device, max_batches: int = 50) -> float:
    model.eval()
    losses = []
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, targets=y)
        losses.append(loss.item())
    model.train()
    if not losses:
        return float("nan")
    return sum(losses) / len(losses)


def lr_at(step: int, warmup: int, total: int, base_lr: float, min_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    ratio = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * ratio))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--source", choices=["local", "hf"], default="local")
    ap.add_argument("--data-dir", default=None, help="local Train/ directory")
    ap.add_argument("--dataset-name", default="Exploration-Lab/CS-781-Capstone")
    ap.add_argument("--hf-config", default="phase_1")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="cap training tokens (for smoke tests)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="cap optimizer steps (for smoke tests)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg_d = load_config(args.config)
    tcfg = cfg_d.get("training", {})
    mcfg = cfg_d.get("model", {})
    sources = cfg_d.get("data", {}).get("sources")

    os.makedirs(args.out, exist_ok=True)
    device = get_device(args.device)
    print(f"[train] device={device} arch={mcfg.get('arch')}")

    # --- corpus text iterator ---
    if args.source == "local":
        if not args.data_dir:
            raise SystemExit("--data-dir is required for --source local")
        text_iter = lambda: iter_local_corpus(args.data_dir, sources)
    else:
        text_iter = lambda: iter_hf_corpus(args.dataset_name, args.hf_config, sources)

    # --- tokenizer ---
    if not os.path.exists(args.tokenizer):
        print("[train] training tokenizer ...")
        train_bpe_tokenizer(text_iter(), vocab_size=mcfg.get("vocab_size", 32000),
                            save_path=args.tokenizer,
                            max_docs=tcfg.get("tokenizer_docs", 200000))
    tok = load_tokenizer(args.tokenizer)
    vocab_size = tok.get_vocab_size()
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0

    # --- encode corpus ---
    print("[train] encoding corpus ...")
    corpus = encode_texts(text_iter(), tok, eos_id, max_tokens=args.max_tokens)
    print(f"[train] total tokens = {len(corpus):,}")
    train_c, val_c = make_train_val_split(corpus, tcfg.get("val_tokens", 5_000_000))

    block_size = mcfg.get("block_size", 512)
    train_ds = BlockDataset(train_c.ids, block_size)
    val_ds = BlockDataset(val_c.ids, block_size)
    bs = tcfg.get("batch_size", 16)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=bs, shuffle=True,
                                               num_workers=tcfg.get("num_workers", 0), drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=bs, shuffle=False,
                                             num_workers=tcfg.get("num_workers", 0))

    # --- model ---
    mc = ModelConfig(arch=mcfg.get("arch", "dense"), vocab_size=vocab_size,
                     n_layer=mcfg.get("n_layer", 8), n_head=mcfg.get("n_head", 8),
                     n_embd=mcfg.get("n_embd", 512), block_size=block_size,
                     dropout=mcfg.get("dropout", 0.0),
                     conv_kernel=mcfg.get("conv_kernel", 4),
                     conv_every=mcfg.get("conv_every", 2),
                     n_enc_layer=mcfg.get("n_enc_layer"),
                     n_dec_layer=mcfg.get("n_dec_layer"))
    model = build_model(mc).to(device)
    n_params = count_parameters(model)
    print(f"[train] parameters = {n_params/1e6:.2f}M (non-embedding "
          f"{count_parameters(model, True)/1e6:.2f}M)")
    if not (50e6 <= n_params <= 300e6):
        print(f"[train] WARNING: {n_params/1e6:.1f}M is outside the required 50M-300M range")

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 else decay).append(p)
    wd = tcfg.get("weight_decay", 0.1)
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": wd},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=tcfg.get("lr", 3e-4), betas=(0.9, 0.95), eps=1e-8)

    total_steps = args.max_steps or tcfg.get("max_steps", 50000)
    warmup = tcfg.get("warmup_steps", 500)
    min_lr = tcfg.get("min_lr", 3e-5)
    grad_clip = tcfg.get("grad_clip", 1.0)
    log_every = tcfg.get("log_every", 50)
    eval_every = tcfg.get("eval_every", 500)
    save_every = tcfg.get("save_every", 1000)
    amp = tcfg.get("amp", True) and device.type in ("cuda", "mps")

    step, t0, best_val = 0, time.time(), float("inf")
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    done = False
    while not done:
        for x, y in train_loader:
            if step >= total_steps:
                done = True
                break
            lr = lr_at(step, warmup, total_steps, tcfg.get("lr", 3e-4), min_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                _, loss = model(x, targets=y)
            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()

            if step % log_every == 0:
                tok_s = (step + 1) * bs * block_size / max(1e-6, time.time() - t0)
                print(f"[step {step:>6}] loss {loss.item():.4f} lr {lr:.2e} "
                      f"{tok_s:,.0f} tok/s ppl {math.exp(min(20, loss.item())):.2f}")

            if step > 0 and step % eval_every == 0:
                vl = evaluate(model, val_loader, device, tcfg.get("eval_batches", 50))
                print(f"[eval  {step:>6}] val_loss {vl:.4f} val_ppl {math.exp(min(20, vl)):.2f}")
                if vl < best_val:
                    best_val = vl
                    torch.save({"model": model.state_dict(), "config": mc.to_dict(),
                                "step": step, "val_loss": vl}, os.path.join(args.out, "best.pt"))
                    print(f"[eval  {step:>6}] new best saved (val_loss {vl:.4f})")

            if step > 0 and step % save_every == 0:
                torch.save({"model": model.state_dict(), "config": mc.to_dict(),
                            "step": step}, os.path.join(args.out, f"ckpt_{step}.pt"))

            step += 1

    torch.save({"model": model.state_dict(), "config": mc.to_dict(), "step": step},
               os.path.join(args.out, "last.pt"))
    meta = {"arch": mc.arch, "params": n_params, "steps": step,
            "best_val_loss": best_val, "vocab_size": vocab_size,
            "block_size": block_size, "config": mc.to_dict()}
    with open(os.path.join(args.out, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[train] done. best_val_loss={best_val:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
