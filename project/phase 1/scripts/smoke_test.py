"""
smoke_test.py -- end-to-end pipeline check on synthetic data.

This does NOT produce a competitive submission. It proves the whole Phase-1
pipeline works: tokenizer -> train (4 architectures) -> generate -> package ->
validate. Run it before spending GPU hours on the real corpus.

    python scripts/smoke_test.py
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from src.llm_core import ModelConfig, build_model, count_parameters  # noqa: E402
from src.data import train_bpe_tokenizer, load_tokenizer, encode_texts, make_train_val_split, BlockDataset  # noqa: E402
from src.generate import generate_one, truncate_words  # noqa: E402
from src.submission import package, validate  # noqa: E402
from src.train import get_device, lr_at  # noqa: E402

ARCHS = ["dense", "encdec", "linear", "hybrid"]


def make_synthetic_corpus(n_docs=400, seed=0):
    random.seed(seed)
    vocab = ("the court held that the appellant respondent petition section act "
             "judgment order appeal tribunal high supreme state counsel evidence "
             "provision constitution article rule proceeding matter issue").split()
    docs = []
    for _ in range(n_docs):
        n = random.randint(120, 260)
        docs.append(" ".join(random.choice(vocab) for _ in range(n)))
    return docs


def make_synthetic_test(n=12, seed=1):
    random.seed(seed)
    vocab = ("the court held that the appellant respondent petition section act "
             "judgment order appeal tribunal high supreme state counsel evidence").split()
    return {str(i + 1): " ".join(random.choice(vocab) for _ in range(512)) for i in range(n)}


def train_tiny(arch, corpus, tok, device, steps=30, block=128, bs=8):
    eos = tok.token_to_id("<|endoftext|>")
    packed = encode_texts(corpus, tok, eos, max_tokens=200_000)
    tr, va = make_train_val_split(packed, 20_000)
    ds = BlockDataset(tr.ids, block)
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)
    mc = ModelConfig(arch=arch, vocab_size=tok.get_vocab_size(), n_layer=3, n_head=4,
                     n_embd=128, block_size=block, dropout=0.0)
    model = build_model(mc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)
    model.train()
    step = 0
    while step < steps:
        for x, y in loader:
            if step >= steps:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step, 5, steps, 3e-3, 3e-4)
            x, y = x.to(device), y.to(device)
            _, loss = model(x, targets=y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
    return model, mc, loss.item()


def main():
    device = get_device("auto")
    print(f"device={device}")
    work = os.path.join(ROOT, "smoke")
    os.makedirs(work, exist_ok=True)

    corpus = make_synthetic_corpus()
    tok_path = os.path.join(work, "tokenizer.json")
    if not os.path.exists(tok_path):
        train_bpe_tokenizer(corpus, vocab_size=512, save_path=tok_path, max_docs=400)
    tok = load_tokenizer(tok_path)
    test = make_synthetic_test()
    test_path = os.path.join(work, "test.json")
    with open(test_path, "w") as f:
        json.dump({k: {"text": v} for k, v in test.items()}, f)

    # keep synthetic output out of the real submissions/ folder
    subs_root = os.path.join(work, "submissions")
    os.makedirs(subs_root, exist_ok=True)
    summaries = []
    for i, arch in enumerate(ARCHS, start=1):
        print(f"\n=== arch {i}: {arch} ===")
        model, mc, final_loss = train_tiny(arch, corpus, tok, device)
        n_params = count_parameters(model)
        preds = {}
        for pid, prompt in test.items():
            cont = generate_one(model, tok, prompt, device, max_new_tokens=64,
                                temperature=0.9, top_p=0.9, top_k=40,
                                repetition_penalty=1.1, block_size=mc.block_size)
            preds[pid] = {"text": cont}
        sub_dir = os.path.join(subs_root, f"submission_{i}_{arch}")
        os.makedirs(sub_dir, exist_ok=True)
        pred_path = os.path.join(sub_dir, "prediction.json")
        with open(pred_path, "w") as f:
            json.dump(preds, f, ensure_ascii=False, indent=2)
        zip_path = os.path.join(subs_root, f"submission_{i}_{arch}.zip")
        package(pred_path, zip_path)
        rep = validate(preds, list(test.keys()))
        print(f"[{arch}] params={n_params/1e6:.2f}M loss={final_loss:.3f} "
              f"zip={os.path.basename(zip_path)} errors={rep['errors']}")
        summaries.append({"arch": arch, "params": n_params, "loss": final_loss,
                          "zip": zip_path, "n_pred": len(preds)})

    with open(os.path.join(work, "summary.json"), "w") as f:
        json.dump(summaries, f, indent=2)
    print("\nAll four architectures trained, generated and packaged successfully.")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
