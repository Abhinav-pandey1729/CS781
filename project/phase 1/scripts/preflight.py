"""Inspect existing models without training or downloading weights/data.

Parameter counts use the real config on the meta device. Behavioral probes use
tiny random models and are correctness diagnostics, not performance experiments.
Exit 1 means a correctness/configuration check failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml

from src.llm_core import ModelConfig, build_model, count_parameters


def causal_probe(model, ids, src=None):
    """Changing future decoder inputs must not change earlier logits."""
    cut = ids.shape[1] // 2
    changed = ids.clone()
    changed[:, cut:] = (changed[:, cut:] + 1) % model.cfg.vocab_size
    kwargs = {} if src is None else {"src": src}
    with torch.no_grad():
        before = model(ids, **kwargs)[0][:, :cut]
        after = model(changed, **kwargs)[0][:, :cut]
    delta = float((before - after).abs().max())
    return {"passed": bool(torch.allclose(before, after, atol=1e-6, rtol=1e-5)),
            "max_logit_delta": delta}


def inspect_config(path, device="cpu", tokenizer=None, prompts=None):
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg = ModelConfig(**config["model"])
    if tokenizer is not None:
        cfg = replace(cfg, vocab_size=tokenizer.get_vocab_size())
    report = {"config": str(path), "arch": cfg.arch, "errors": [], "notes": []}
    if cfg.n_embd % cfg.n_head or (cfg.n_embd // cfg.n_head) % 2:
        raise ValueError("Embedding dimension must divide into heads with even dimensions for RoPE")
    with torch.device("meta"):
        real = build_model(cfg)
    report["parameters"] = count_parameters(real)
    report["parameters_millions"] = round(report["parameters"] / 1e6, 6)
    if not 50_000_000 <= report["parameters"] <= 300_000_000:
        report["errors"].append("Parameter count is outside 50M–300M")
    del real

    # Independent tiny sizes ensure the audit fits on CPU, even for large configs.
    tiny = replace(cfg, vocab_size=64, n_embd=32, n_head=4, n_layer=2,
                   n_enc_layer=2, n_dec_layer=2, block_size=16, dropout=0.0)
    torch.manual_seed(0)
    model = build_model(tiny).to(device).eval()
    ids = torch.randint(0, tiny.vocab_size, (2, 12), device=device)
    targets = torch.randint(0, tiny.vocab_size, ids.shape, device=device)
    report["causal_as_called_by_trainer"] = causal_probe(model, ids)
    if not report["causal_as_called_by_trainer"]["passed"]:
        report["errors"].append("Future-token leakage with model(x, targets=y), the current trainer interface")
    if cfg.arch == "encdec":
        report["causal_with_fixed_source"] = causal_probe(model, ids, src=ids[:, :4].clone())
        report["notes"].append("Fixed-source probe keeps src independent of all perturbed decoder tokens")

    _, loss = model(ids, targets=targets)
    loss.backward()
    finite = bool(torch.isfinite(loss)) and all(
        bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None
    )
    report["float32_forward_backward_finite"] = finite
    if not finite:
        report["errors"].append("Non-finite float32 loss/gradients")
    model.zero_grad(set_to_none=True)

    # Exercise dtype propagation. CPU BF16 is a diagnostic, not a GPU benchmark.
    dtype = torch.bfloat16
    if torch.device(device).type == "cuda" and not torch.cuda.is_bf16_supported():
        dtype = torch.float16
    report["autocast_device"] = str(device)
    report["autocast_dtype"] = str(dtype)
    try:
        with torch.autocast(torch.device(device).type, dtype=dtype):
            _, amp_loss = model(ids, targets=targets)
        amp_loss.backward()
        report["autocast_forward_backward_finite"] = bool(torch.isfinite(amp_loss)) and all(
            bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None
        )
        if not report["autocast_forward_backward_finite"]:
            report["errors"].append("Non-finite autocast loss/gradients")
    except (RuntimeError, TypeError) as exc:
        report["autocast_forward_backward_finite"] = False
        report["errors"].append(f"Autocast failure: {exc}")

    if cfg.arch == "linear":
        batch = config.get("training", {}).get("batch_size", 1)
        elements = batch * cfg.n_head * cfg.block_size * (cfg.n_embd // cfg.n_head) ** 2
        report["linear_one_BHTDD_tensor_gib_float32"] = elements * 4 / 2**30
        report["notes"].append("Current linear attention allocates both kv and kv_cum, plus backward storage")
    if cfg.block_size <= 512:
        report["notes"].append("Context is <=512 TOKENS; official prompts contain 512 WORDS")
    if tokenizer is not None and prompts is not None:
        lengths = sorted(len(tokenizer.encode(text).ids) for text in prompts.values())
        if lengths:
            report["prompt_tokens"] = {"min": lengths[0], "max": lengths[-1],
                                       "exceed_context": sum(n > cfg.block_size for n in lengths),
                                       "total": len(lengths)}
    report["passed"] = not report["errors"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=[str(p) for p in sorted(
        (Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--tokenizer", help="Use actual tokenizer vocabulary for parameter counts")
    parser.add_argument("--test", help="Measure prompt lengths; requires --tokenizer")
    parser.add_argument("--out", help="Optional JSON diagnostic report")
    args = parser.parse_args()
    if args.test and not args.tokenizer:
        parser.error("--test requires --tokenizer")
    tok = prompts = None
    if args.tokenizer:
        from src.data import load_tokenizer, load_test_prompts
        tok = load_tokenizer(args.tokenizer)
        prompts = load_test_prompts(args.test) if args.test else None
    torch.set_num_threads(1)
    reports = []
    for path in args.configs:
        try:
            reports.append(inspect_config(path, args.device, tok, prompts))
        except Exception as exc:
            reports.append({"config": path, "passed": False, "errors": [str(exc)]})
    output = json.dumps({"diagnostic_only": True, "models": reports}, indent=2)
    print(output)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output + "\n", encoding="utf-8")
    raise SystemExit(0 if all(r["passed"] for r in reports) else 1)


if __name__ == "__main__":
    main()
