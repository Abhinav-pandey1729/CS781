"""Build the filled Assignment-3 notebook from the implemented source files.

This only edits notebook JSON (and reads the .py implementation files); it does not
execute any of the assignment code.
"""
import json
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB = ROOT / "CS781_Assignment_3_Questions.ipynb"


def read(p):
    return (ROOT / p).read_text(encoding="utf-8").rstrip("\n")


def wf(fname, body):
    return "%%writefile " + fname + "\n" + body.rstrip("\n")


CELLS = {}

# ---------------------------------------------------------------------------
# Section 0.2 -- A1 tokenizer hook
# ---------------------------------------------------------------------------
CELLS[13] = wf("a1_tokenizer.py", read("a1_tokenizer.py"))

# ---------------------------------------------------------------------------
# Q1.1 -- attention.py (scratch MHA)
# ---------------------------------------------------------------------------
CELLS[17] = wf("attention.py", read("_versions/q1_attention.py"))

# ---------------------------------------------------------------------------
# Q1.2 -- model_arch.py (scratch decoder LM)
# ---------------------------------------------------------------------------
CELLS[19] = wf("model_arch.py", read("_versions/q1_model_arch.py"))

# ---------------------------------------------------------------------------
# Q1.3 -- baseline training
# ---------------------------------------------------------------------------
CELLS[22] = r'''# TODO 1.3: train the baseline model, verify the parameter budget, and evaluate held-out perplexity.
from torch.utils.data import DataLoader


def train_lm(cfg, steps, lr=3e-4, batch_size=None, seed=SEED, log_every=None, window=None,
             optimizer_name="adamw"):
    """Train a fresh DecoderLM under `cfg` for `steps` optimizer steps.

    Returns a dict with the trained model, the per-step training-loss curve, the
    optimizer-step indices at which the loss was recorded, and the elapsed time.
    `window` overrides the token-window length used to build training examples
    (defaults to cfg.max_seq_len), which Q3.5 uses for the length-extrapolation pair.
    """
    reset_seed(seed)
    model = DecoderLM(cfg).to(device)
    bs = batch_size or TRAIN_BATCH_SIZE
    seq = window or cfg.max_seq_len
    dataset = TokenDataset(train_ids, seq)
    loader = DataLoader(dataset, batch_size=bs, shuffle=True, drop_last=True)

    if optimizer_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    loss_curve, step_indices = [], []
    t0 = time.time()
    step = 0
    while step < steps:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            loss_curve.append(loss.item())
            step_indices.append(step)
            if log_every and step % log_every == 0:
                print(f"  step {step}/{steps}  loss={loss.item():.4f}  elapsed={time.time()-t0:.1f}s")
            if step >= steps:
                break
    return {"model": model, "loss_curve": loss_curve, "step_indices": step_indices,
            "elapsed": time.time() - t0, "steps": steps}


reset_seed()
cfg = LMConfig(vocab_size=VOCAB_SIZE, d_model=MODEL_DIM, n_layers=MODEL_LAYERS, n_heads=4,
               n_kv_heads=4, d_ff=MODEL_FF, max_seq_len=MODEL_SEQ_LEN,
               pos_emb_type="sinusoidal", norm_first=False)
model = DecoderLM(cfg).to(device)
n_params = assert_within_budget(model)
print(f"baseline: {n_params:,} parameters | d_model={cfg.d_model} layers={cfg.n_layers} "
      f"heads={cfg.n_heads} d_ff={cfg.d_ff} seq_len={cfg.max_seq_len}")

baseline_run = train_lm(cfg, TRAIN_STEPS, lr=3e-4, log_every=max(1, TRAIN_STEPS // 10))
model = baseline_run["model"]
train_loss_curve = baseline_run["loss_curve"]
ACTUAL_TRAIN_STEPS = baseline_run["steps"]
held_out_perplexity = perplexity_of_texts(model, tokenizer, held_out, device, max_len=cfg.max_seq_len)
print(f"trained for {ACTUAL_TRAIN_STEPS} steps in {baseline_run['elapsed']:.1f}s ({device}); "
      f"final train loss={train_loss_curve[-1]:.4f}; held-out ppl={held_out_perplexity:.3f}")

plt.figure(figsize=(7, 4))
plt.plot(baseline_run["step_indices"], train_loss_curve, label="baseline (MHA + sinusoidal)")
plt.xlabel("optimizer step")
plt.ylabel("cross-entropy loss")
plt.title(f"Q1.3 baseline training loss ({device}, {n_params/1e6:.3f}M params)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
'''

# ---------------------------------------------------------------------------
# Q1.4 -- attention scaling ablation
# ---------------------------------------------------------------------------
CELLS[24] = r'''# TODO 1.4: run the controlled attention-score scaling ablation.
attention_scaling_results = []
for label, scale in [("standard", None), ("unscaled", 1.0)]:
    cfg_a = LMConfig(vocab_size=VOCAB_SIZE, d_model=MODEL_DIM, n_layers=MODEL_LAYERS, n_heads=4,
                     n_kv_heads=4, d_ff=MODEL_FF, max_seq_len=MODEL_SEQ_LEN,
                     pos_emb_type="sinusoidal", attention_scale=scale, norm_first=False)
    run = train_lm(cfg_a, TRAIN_STEPS, lr=3e-4)
    ppl = perplexity_of_texts(run["model"], tokenizer, held_out, device, max_len=cfg_a.max_seq_len)
    attention_scaling_results.append({
        "label": label,
        "attention_scale": scale,
        "held_out_ppl": ppl,
        "train_loss_curve": run["loss_curve"],
    })
    shown = "1/sqrt(d_head)" if scale is None else scale
    print(f"{label:>9}: attention_scale={shown:<12} final loss={run['loss_curve'][-1]:.4f} "
          f"held-out ppl={ppl:.3f}")

plt.figure(figsize=(7, 4))
for row in attention_scaling_results:
    plt.plot(row["train_loss_curve"], label=f"{row['label']} (scale={row['attention_scale']})")
plt.xlabel("optimizer step")
plt.ylabel("cross-entropy loss")
plt.title(f"Q1.4 attention-score scaling ablation ({device})")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
'''

# ---------------------------------------------------------------------------
# Q1.5 -- extrinsic probes
# ---------------------------------------------------------------------------
CELLS[26] = r'''# TODO 1.5: implement your extrinsic probe set here (closed QA + forced choice + free-form).
@torch.no_grad()
def continuation_logprob(prompt, continuation):
    """Total log-probability the model assigns to `continuation` after `prompt`."""
    p_ids = tokenizer.encode(prompt)
    c_ids = tokenizer.encode(continuation)
    if len(c_ids) == 0:
        return 0.0
    ids = p_ids + c_ids
    x = torch.tensor(ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
    logits = model(x)
    logprobs = F.log_softmax(logits, dim=-1)[0]
    total = 0.0
    for j, tid in enumerate(c_ids):
        total += logprobs[len(p_ids) - 1 + j, tid].item()
    return total


# --- A. Closed QA / cloze-style probes -------------------------------------------------
closed_qa_probes = [
    ("Harry Potter's owl is named", "Hedwig"),
    ("Harry Potter's best friends are Ron Weasley and", "Hermione"),
    ("The school of witchcraft and wizardry is called", "Hogwarts"),
    ("The headmaster of Hogwarts is Professor", "Dumbledore"),
    ("The sport played on broomsticks at Hogwarts is", "Quidditch"),
    ("The teacher who turns into a cat is Professor", "McGonagall"),
]
closed_qa_rows = []
for prompt, answer in closed_qa_probes:
    lp = continuation_logprob(prompt, answer)
    ans_first = tokenizer.encode(answer)[0]
    with torch.no_grad():
        p_ids = tokenizer.encode(prompt) or [0]
        probs = F.softmax(model(torch.tensor(p_ids, device=device).unsqueeze(0))[0, -1], dim=-1)
        top1 = int(torch.argmax(probs).item())
    row = {"prompt": prompt, "expected": answer, "answer_logprob": lp,
           "p_expected_first_token": probs[ans_first].item(), "top1_matches": top1 == ans_first}
    closed_qa_rows.append(row)
    print(f"[closed-QA] {prompt!r:55s} -> {answer!r:12s} logprob={lp:+.2f} "
          f"p(ans)={probs[ans_first].item():.3f} top1={row['top1_matches']}")

# --- B. Forced-choice probes -----------------------------------------------------------
forced_choice_probes = [
    ("Harry raised his wand and shouted, Expecto", " Patronum", " Toaster"),
    ("The houses of Hogwarts are Gryffindor, Slytherin, Ravenclaw and", " Hufflepuff", " Volvo"),
    ("Harry's lightning-shaped scar is on his", " forehead", " refrigerator"),
    ("Ron Weasley's pet rat is named", " Scabbers", " Microwave"),
    ("The potions master with greasy black hair is Professor", " Snape", " Bunsen"),
    ("Hagrid's three-headed dog is named", " Fluffy", " Susan"),
]
forced_choice_rows = []
n_correct = 0
for prefix, correct_cand, distractor in forced_choice_probes:
    s_correct = continuation_logprob(prefix, correct_cand)
    s_distractor = continuation_logprob(prefix, distractor)
    preferred = correct_cand if s_correct > s_distractor else distractor
    ok = s_correct > s_distractor
    n_correct += int(ok)
    forced_choice_rows.append({"prefix": prefix, "correct": correct_cand, "distractor": distractor,
                               "score_correct": s_correct, "score_distractor": s_distractor,
                               "preferred": preferred, "correct_prediction": ok})
    print(f"[forced-choice] {prefix!r:55s} correct={s_correct:+.2f} distract={s_distractor:+.2f} "
          f"-> {preferred!r} {'OK' if ok else 'X'}")
extrinsic_probe_accuracy = n_correct / len(forced_choice_probes)
print(f"forced-choice accuracy = {n_correct}/{len(forced_choice_probes)} = {extrinsic_probe_accuracy:.3f}")

# --- C. Free-form continuation probes (qualitative) ------------------------------------
@torch.no_grad()
def generate(prompt, n_new=30, temperature=0.8, top_k=50, seed=SEED):
    reset_seed(seed)
    ids = tokenizer.encode(prompt)
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    out = list(ids)
    for _ in range(n_new):
        logits = model(x[:, -cfg.max_seq_len:])[:, -1, :] / temperature
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        out.append(int(nxt.item()))
        x = torch.cat([x, nxt], dim=1)
    return tokenizer.decode(out)


continuation_probes = [
    "Harry stepped into the Great Hall and",
    "Hermione opened the book and said,",
    "You're a wizard, Harry, said",
]
continuation_outputs = []
for p in continuation_probes:
    text = generate(p)
    continuation_outputs.append({"prompt": p, "continuation": text})
    print(f"[continuation] {p!r}\n   -> {text!r}")

print("\nInterpretation: score the closed-QA and forced-choice rows numerically above; the "
      "free-form continuations are judged qualitatively (coherence, repetition, entity use).")
'''

# ---------------------------------------------------------------------------
# Q1.6 -- perplexity vs training tokens
# ---------------------------------------------------------------------------
CELLS[28] = r'''# TODO 1.6: evaluate held-out perplexity at several training checkpoints (vs tokens seen).
from torch.utils.data import DataLoader

checkpoint_steps = sorted(set(max(1, TRAIN_STEPS * k // 8) for k in range(1, 9)))
cfg_ck = LMConfig(vocab_size=VOCAB_SIZE, d_model=MODEL_DIM, n_layers=MODEL_LAYERS, n_heads=4,
                  n_kv_heads=4, d_ff=MODEL_FF, max_seq_len=MODEL_SEQ_LEN,
                  pos_emb_type="sinusoidal", norm_first=False)
reset_seed()
ck_model = DecoderLM(cfg_ck).to(device)

dataset_ck = TokenDataset(train_ids, cfg_ck.max_seq_len)
loader_ck = DataLoader(dataset_ck, batch_size=TRAIN_BATCH_SIZE, shuffle=True, drop_last=True)
opt_ck = torch.optim.Adam(ck_model.parameters(), lr=3e-4)

tokens_per_step = TRAIN_BATCH_SIZE * cfg_ck.max_seq_len
max_step = checkpoint_steps[-1]
ppl_curve, tokens_seen_curve = [], []
target_idx = 0
step = 0
ck_model.train()
while step < max_step:
    for x, y in loader_ck:
        x, y = x.to(device), y.to(device)
        logits = ck_model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt_ck.zero_grad(set_to_none=True)
        loss.backward()
        opt_ck.step()
        step += 1
        if target_idx < len(checkpoint_steps) and step == checkpoint_steps[target_idx]:
            ck_model.eval()
            p = perplexity_of_texts(ck_model, tokenizer, held_out, device, max_len=cfg_ck.max_seq_len)
            ck_model.train()
            ppl_curve.append(p)
            tokens_seen_curve.append(step * tokens_per_step)
            print(f"  checkpoint step={step}  tokens_seen={step*tokens_per_step:,}  held_out_ppl={p:.3f}")
            target_idx += 1
        if step >= max_step:
            break

plt.figure(figsize=(7, 4))
plt.plot(tokens_seen_curve, ppl_curve, marker="o", label="held-out perplexity")
plt.xlabel("training tokens seen")
plt.ylabel("held-out perplexity")
plt.title(f"Q1.6 perplexity vs training tokens ({device})")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
print("Discuss from this curve whether perplexity is still improving or has plateaued.")
'''

# ---------------------------------------------------------------------------
# Q1.7 -- highest-loss tokens
# ---------------------------------------------------------------------------
CELLS[30] = r'''# TODO 1.7: compute token-level NLLs on several held-out sentences.
@torch.no_grad()
def token_nlls(sentence):
    ids = tokenizer.encode(sentence)[: cfg.max_seq_len + 1]
    if len(ids) < 2:
        return [], [], ids
    x = torch.tensor(ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
    y = torch.tensor(ids[1:], dtype=torch.long, device=device).unsqueeze(0)
    logp = F.log_softmax(model(x), dim=-1)
    nll = (-logp[0, torch.arange(y.size(1)), y[0]]).tolist()
    toks = [tokenizer.decode([t]).strip() for t in y[0].tolist()]
    return toks, nll, ids


hard_rows = []
print("Highest-loss target tokens per held-out sentence:")
for s in held_out[:4]:
    toks, nll, ids = token_nlls(s)
    order = sorted(range(len(nll)), key=lambda i: -nll[i])[:5]
    pretty = [(toks[i], round(nll[i], 2)) for i in order]
    print(f"\n  sentence: {s[:80]!r}...\n    hardest: {pretty}")
    hard_rows.append({"sentence": s, "hardest": pretty})

# Aggregate the single hardest tokens across all sentences.
flat = []
for s in held_out:
    toks, nll, _ = token_nlls(s)
    flat.extend(zip(toks, nll))
flat.sort(key=lambda kv: -kv[1])
print("\nGlobal hardest target tokens across the held-out set:")
for tok, val in flat[:15]:
    print(f"  {tok!r:20s} nll={val:.2f}")
print("\nGroup them (proper nouns / rare subwords / punctuation / function words) in the write-up.")
'''

# ---------------------------------------------------------------------------
# Q1.8 -- embedding geometry
# ---------------------------------------------------------------------------
CELLS[32] = r'''# TODO 1.8: inspect learned embedding geometry.
emb = model.tok_emb.weight.detach().cpu()   # (vocab, d_model)


def word_vector(word):
    """Aggregate multi-BPE words by averaging the embeddings of their pieces."""
    ids = [i for i in tokenizer.encode(word) if 0 <= i < emb.shape[0]]
    if not ids:
        return None
    return emb[ids].mean(dim=0)


def cosine(u, v):
    return float(F.cosine_similarity(u.unsqueeze(0), v.unsqueeze(0), dim=-1).item())


def nearest(word, k=5):
    v = word_vector(word)
    if v is None:
        return []
    sims = F.cosine_similarity(v.unsqueeze(0), emb, dim=-1)
    top = torch.topk(sims, k + 1)
    out = []
    for score, idx in zip(top.values.tolist(), top.indices.tolist()):
        piece = tokenizer.decode([idx]).strip()
        out.append((piece, round(score, 3)))
    return out


selected = ["Harry", "Ron", "Hermione", "Hagrid", "Dumbledore", "Voldemort",
            "wand", "magic", "school", "boy"]
print("Pairwise cosine similarities between selected character names / common nouns:")
print("          " + " ".join(f"{w[:7]:>7s}" for w in selected))
for a in selected:
    va = word_vector(a)
    row = []
    for b in selected:
        vb = word_vector(b)
        row.append(f"{cosine(va, vb):7.2f}" if va is not None and vb is not None else "   n/a ")
    print(f"{a[:9]:>9s} " + " ".join(row))

print("\nNearest neighbours in embedding space:")
for w in selected:
    print(f"  {w:>10s} -> {nearest(w, 5)}")
print("\nDecide whether this structure is interpretable or better explained by co-occurrence/frequency.")
'''

# ---------------------------------------------------------------------------
# Q1.9 -- dialogue vs narration
# ---------------------------------------------------------------------------
CELLS[34] = r'''# TODO 1.9: split the held-out set into dialogue-heavy and narration-heavy subsets.
dialogue_sentences = [s for s in held_out if '"' in s or "\u201c" in s]
narration_sentences = [s for s in held_out if s not in dialogue_sentences]
ppl_dialogue = perplexity_of_texts(model, tokenizer, dialogue_sentences, device, max_len=cfg.max_seq_len)
ppl_narration = perplexity_of_texts(model, tokenizer, narration_sentences, device, max_len=cfg.max_seq_len)
print(f"dialogue  sentences: {len(dialogue_sentences):2d}  ppl={ppl_dialogue:.3f}")
print(f"narration sentences: {len(narration_sentences):2d}  ppl={ppl_narration:.3f}")
print(f"difference (dialogue - narration): {ppl_dialogue - ppl_narration:+.3f}")
print("Rule: a sentence is 'dialogue' if it contains a quotation mark, else 'narration'.")
'''

# ---------------------------------------------------------------------------
# Q1.10 -- save Q1 artifacts
# ---------------------------------------------------------------------------
CELLS[36] = r'''# TODO 1.10: save the Q1 submission artifacts for autograding
metrics_q1 = {
    "held_out_perplexity": held_out_perplexity,
    "train_loss_curve": train_loss_curve,
    "attention_scaling_results": attention_scaling_results,
    "extrinsic_probe_accuracy": extrinsic_probe_accuracy,
}
save_submission("submissions/q1", model,
                {"question": "q1", "smoke_test": SMOKE_TEST, **cfg.__dict__},
                metrics_q1, VOCAB_SIZE)

log_result("q1_held_out_perplexity", held_out_perplexity)
log_result("q1_attention_scaling_results", attention_scaling_results)

# Keep the Q1 scratch model around for the Q5 matched comparison.
q1_scratch_model = model
'''

# ---------------------------------------------------------------------------
# Q2.1 -- attention.py (GQA/MQA + MLA)
# ---------------------------------------------------------------------------
CELLS[39] = wf("attention.py", read("_versions/q2_attention.py"))

# ---------------------------------------------------------------------------
# Q2.2 -- model_arch.py (n_kv_heads + attention_type)
# ---------------------------------------------------------------------------
CELLS[41] = wf("model_arch.py", read("_versions/q2_model_arch.py"))

# ---------------------------------------------------------------------------
# Q2.3 -- four-configuration experiment
# ---------------------------------------------------------------------------
CELLS[44] = r'''# TODO 2.3: train four matched variants (n_heads=8): MHA, GQA, MQA, and MLA.
Q2_N_HEADS = 8
KV_LATENT_DIM = max(8, MODEL_DIM // 4)   # stated choice for MLA: r = d_model / 4
print(f"Q2 matched setting: n_heads={Q2_N_HEADS}, MLA kv_latent_dim={KV_LATENT_DIM}")

q2_variants = [
    ("mha", {"attention_type": "standard", "n_kv_heads": 8,    "kv_latent_dim": None}),
    ("gqa", {"attention_type": "standard", "n_kv_heads": 2,    "kv_latent_dim": None}),
    ("mqa", {"attention_type": "standard", "n_kv_heads": 1,    "kv_latent_dim": None}),
    ("mla", {"attention_type": "mla",      "n_kv_heads": None, "kv_latent_dim": KV_LATENT_DIM}),
]

results_q2 = []
q2_loss_curves = {}
q2_models = {}
gqa_model_q2 = gqa_cfg_q2 = None

for label, spec in q2_variants:
    cfg2 = LMConfig(vocab_size=VOCAB_SIZE, d_model=MODEL_DIM, n_layers=MODEL_LAYERS,
                    n_heads=Q2_N_HEADS, n_kv_heads=spec["n_kv_heads"], d_ff=MODEL_FF,
                    max_seq_len=MODEL_SEQ_LEN, dropout=0.1, pos_emb_type="sinusoidal",
                    attention_type=spec["attention_type"], kv_latent_dim=spec["kv_latent_dim"])
    run = train_lm(cfg2, TRAIN_STEPS, lr=3e-4)
    m = run["model"]
    m.eval()
    ppl = perplexity_of_texts(m, tokenizer, held_out, device, max_len=cfg2.max_seq_len)
    d_ppl = perplexity_of_texts(m, tokenizer, dialogue_sentences, device, max_len=cfg2.max_seq_len)
    n_ppl = perplexity_of_texts(m, tokenizer, narration_sentences, device, max_len=cfg2.max_seq_len)

    D, L, dh = cfg2.d_model, cfg2.n_layers, cfg2.d_model // cfg2.n_heads
    if label == "mla":
        kv_params = 3 * D * cfg2.kv_latent_dim * L
        cache_bytes = cfg2.kv_latent_dim * L * 4
    else:
        kv_params = 2 * D * spec["n_kv_heads"] * dh * L
        cache_bytes = 2 * spec["n_kv_heads"] * dh * L * 4
    n_par = count_parameters(m)
    results_q2.append({
        "attention_type": label,
        "n_kv_heads": spec["n_kv_heads"],
        "kv_latent_dim": spec["kv_latent_dim"],
        "params": int(n_par),
        "kv_projection_params": int(kv_params),
        "held_out_ppl": ppl,
        "dialogue_ppl": d_ppl,
        "narration_ppl": n_ppl,
        "kv_cache_bytes_per_token": int(cache_bytes),
    })
    q2_loss_curves[label] = run["loss_curve"]
    q2_models[label] = m
    print(f"{label:>3}: held_out_ppl={ppl:.3f}  dlg={d_ppl:.3f}  nar={n_ppl:.3f}  "
          f"params={n_par:,}  kv_params={kv_params:,}  cache/token={cache_bytes:,}B")
    if label == "gqa":
        gqa_model_q2, gqa_cfg_q2 = m, cfg2
'''

# ---------------------------------------------------------------------------
# Q2.4 -- quality vs attention variant
# ---------------------------------------------------------------------------
CELLS[46] = r'''# TODO 2.4: categorical PPL plot and labelled PPL-vs-cache plot for all four variants.
labels = [r["attention_type"] for r in results_q2]
ppls = [r["held_out_ppl"] for r in results_q2]

plt.figure(figsize=(6, 4))
bars = plt.bar(labels, ppls, color=["#4c72b0", "#55a868", "#c44e52", "#8172b3"])
for b, v in zip(bars, ppls):
    plt.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom")
plt.xlabel("attention variant")
plt.ylabel("held-out perplexity")
plt.title(f"Q2.4 quality by attention variant ({device})")
plt.grid(alpha=0.3, axis="y")
plt.show()

plt.figure(figsize=(6, 4))
for r in results_q2:
    plt.scatter(r["kv_cache_bytes_per_token"], r["held_out_ppl"], s=60)
    plt.annotate(r["attention_type"], (r["kv_cache_bytes_per_token"], r["held_out_ppl"]),
                 textcoords="offset points", xytext=(6, 4))
plt.xscale("log")
plt.xlabel("theoretical FP32 KV-cache bytes per token (log scale)")
plt.ylabel("held-out perplexity")
plt.title(f"Q2.4 quality vs KV-cache size ({device})")
plt.grid(alpha=0.3)
plt.show()
print("Discuss: gradual degradation from MHA->GQA->MQA? Interpret MLA separately (latent compression).")
'''

# ---------------------------------------------------------------------------
# Q2.5 -- parameter / KV accounting
# ---------------------------------------------------------------------------
CELLS[48] = r'''# TODO 2.5: verify KV-path tensor counts; compare MQA and MLA against MHA.
by_variant = {r["attention_type"]: r for r in results_q2}
mha = by_variant["mha"]

def actual_kv_params(model):
    """Sum the actual KV-path weight tensors (excludes q/out projections)."""
    total = 0
    for block in model.blocks:
        attn = block.attn
        if hasattr(attn, "kv_down_proj"):     # MLA
            total += sum(getattr(attn, n).weight.numel()
                         for n in ("kv_down_proj", "k_up_proj", "v_up_proj"))
        else:                                  # standard MHA/GQA/MQA
            total += attn.k_proj.weight.numel() + attn.v_proj.weight.numel()
    return total


print(f"{'variant':>5} {'kv_params':>12} {'actual':>12} {'saved_vs_MHA':>14} {'frac_of_MHA_total':>18} "
      f"{'cache_bytes':>12} {'cache_reduction':>16}")
for name in ("mha", "gqa", "mqa", "mla"):
    r = by_variant[name]
    actual = actual_kv_params(q2_models[name])
    saved = mha["kv_projection_params"] - r["kv_projection_params"]
    frac = saved / mha["params"]
    cache_red = 1 - r["kv_cache_bytes_per_token"] / mha["kv_cache_bytes_per_token"]
    print(f"{name:>5} {r['kv_projection_params']:>12,} {actual:>12,} {saved:>14,} "
          f"{frac:>18.4f} {r['kv_cache_bytes_per_token']:>12,} {cache_red:>15.2%}")
    assert actual == r["kv_projection_params"], f"{name}: tensor count != formula ({actual})"
print("\nExplanation of why cache savings and total-parameter savings differ is required in the write-up.")
'''

# ---------------------------------------------------------------------------
# Q2.6 -- dialogue x attention interaction
# ---------------------------------------------------------------------------
CELLS[50] = r'''# TODO 2.6: report MQA-minus-MHA and MLA-minus-MHA PPL gaps for dialogue / narration.
def gaps(name):
    r, base = by_variant[name], by_variant["mha"]
    return (r["dialogue_ppl"] - base["dialogue_ppl"], r["narration_ppl"] - base["narration_ppl"])

mqa_d, mqa_n = gaps("mqa")
mla_d, mla_n = gaps("mla")
print(f"MQA - MHA:  dialogue {mqa_d:+.3f}   narration {mqa_n:+.3f}   (|diff| {abs(mqa_d - mqa_n):.3f})")
print(f"MLA - MHA:  dialogue {mla_d:+.3f}   narration {mla_n:+.3f}   (|diff| {abs(mla_d - mla_n):.3f})")
print("State whether the data supports or contradicts the idea that heavier KV sharing affects "
      "dialogue differently from narration.")
'''

# ---------------------------------------------------------------------------
# Q2.7 -- save Q2 artifacts
# ---------------------------------------------------------------------------
CELLS[52] = r'''# TODO 2.7: save the required GQA checkpoint and all four experiment rows.
metrics_q2 = {"per_config_results": results_q2}
save_submission("submissions/q2", gqa_model_q2,
                {"question": "q2", "smoke_test": SMOKE_TEST, **gqa_cfg_q2.__dict__},
                metrics_q2, VOCAB_SIZE)
log_result("q2_results", results_q2)
# Saved BEFORE the Q3 cells overwrite attention.py and model_arch.py.
'''

# ---------------------------------------------------------------------------
# Q3.1 -- rope.py
# ---------------------------------------------------------------------------
CELLS[55] = wf("rope.py", read("rope.py"))

# ---------------------------------------------------------------------------
# Q3.2 -- attention.py + model_arch.py (RoPE integration)
# ---------------------------------------------------------------------------
CELLS[57] = wf("attention.py", read("attention.py"))
CELLS[58] = wf("model_arch.py", read("model_arch.py"))

# ---------------------------------------------------------------------------
# Q3.3 -- relative-position invariance
# ---------------------------------------------------------------------------
CELLS[61] = r'''# TODO 3.3: relative-position invariance unit test using build_rope_cache / apply_rope.
torch.manual_seed(0)
d_head = 16
cos, sin = build_rope_cache(max_seq_len=300, d_head=d_head)
q_vec = torch.randn(1, 1, 1, d_head)
k_vec = torch.randn(1, 1, 1, d_head)


def rotated_dot(m, n):
    q_rot = apply_rope(q_vec, cos[m:m + 1], sin[m:m + 1])
    k_rot = apply_rope(k_vec, cos[n:n + 1], sin[n:n + 1])
    return (q_rot * k_rot).sum().item()


same_distance = abs(rotated_dot(5, 2) - rotated_dot(205, 202))   # both displacement 3
diff_distance = abs(rotated_dot(5, 2) - rotated_dot(45, 2))      # displacement 3 vs 43
print(f"(m,n)=(5,2) dot = {rotated_dot(5, 2):.10f}")
print(f"(m,n)=(205,202) dot = {rotated_dot(205, 202):.10f}")
print(f"|difference| for equal displacement (3) at far-apart absolute positions = {same_distance:.3e}")
print(f"|difference| for a clearly different displacement (3 vs 43)          = {diff_distance:.3e}")
print("A small same-distance discrepancy (<1e-2) confirms RoPE depends on relative offset; the "
      "clearly larger different-displacement value confirms apply_rope is not a no-op.")
'''

# ---------------------------------------------------------------------------
# Q3.4 -- matched sinusoidal vs RoPE
# ---------------------------------------------------------------------------
CELLS[63] = r'''# TODO 3.4: compare the seed-matched sinusoidal and RoPE models at normal evaluation length.

# Carry-forward rule: lowest finite held-out PPL among MHA/GQA/MQA (exclude MLA).
standard_rows = [r for r in results_q2 if r["attention_type"] in ("mha", "gqa", "mqa")]
best_q2 = min(standard_rows, key=lambda r: r["held_out_ppl"])
Q3_N_KV_HEADS = best_q2["n_kv_heads"]
print(f"Q3 carries forward Q2's best standard attention: {best_q2['attention_type']} "
      f"(n_kv_heads={Q3_N_KV_HEADS}, ppl={best_q2['held_out_ppl']:.3f})")

def q3_cfg(pos_emb, max_seq_len=None):
    return LMConfig(vocab_size=VOCAB_SIZE, d_model=MODEL_DIM, n_layers=MODEL_LAYERS,
                    n_heads=Q2_N_HEADS, n_kv_heads=Q3_N_KV_HEADS, d_ff=MODEL_FF,
                    max_seq_len=max_seq_len or MODEL_SEQ_LEN, dropout=0.1, pos_emb_type=pos_emb)

sin_cfg = q3_cfg("sinusoidal")
rope_cfg = q3_cfg("rope")
sin_run = train_lm(sin_cfg, TRAIN_STEPS, lr=3e-4)
rope_run = train_lm(rope_cfg, TRAIN_STEPS, lr=3e-4)
ppl_sin = perplexity_of_texts(sin_run["model"], tokenizer, held_out, device, max_len=sin_cfg.max_seq_len)
ppl_rope = perplexity_of_texts(rope_run["model"], tokenizer, held_out, device, max_len=rope_cfg.max_seq_len)
print(f"sinusoidal held-out ppl = {ppl_sin:.3f}")
print(f"rope       held-out ppl = {ppl_rope:.3f}   (delta {ppl_rope - ppl_sin:+.3f})")

plt.figure(figsize=(7, 4))
plt.plot(sin_run["loss_curve"], label="sinusoidal")
plt.plot(rope_run["loss_curve"], label="RoPE")
plt.xlabel("optimizer step")
plt.ylabel("cross-entropy loss")
plt.title(f"Q3.4 matched sinusoidal vs RoPE loss ({device})")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

rope_model_q3, rope_cfg_q3 = rope_run["model"], rope_cfg
log_result("q3_ppl_comparison", {"sinusoidal": ppl_sin, "rope": ppl_rope})
'''

# ---------------------------------------------------------------------------
# Q3.5 -- matched + length extrapolation
# ---------------------------------------------------------------------------
CELLS[65] = r'''# TODO 3.5: matched short-context pair (64-token windows, 128-position capacity) + length eval.
sin_cfg128 = q3_cfg("sinusoidal", max_seq_len=128)
rope_cfg128 = q3_cfg("rope", max_seq_len=128)
sin_run128 = train_lm(sin_cfg128, TRAIN_STEPS, lr=3e-4, window=64)
rope_run128 = train_lm(rope_cfg128, TRAIN_STEPS, lr=3e-4, window=64)

ppl_sin_64 = perplexity_of_texts(sin_run128["model"], tokenizer, held_out, device, max_len=64)
ppl_sin_128 = perplexity_of_texts(sin_run128["model"], tokenizer, held_out, device, max_len=128)
ppl_rope_64 = perplexity_of_texts(rope_run128["model"], tokenizer, held_out, device, max_len=64)
ppl_rope_128 = perplexity_of_texts(rope_run128["model"], tokenizer, held_out, device, max_len=128)

print(f"sinusoidal: ppl@64={ppl_sin_64:.3f}  ppl@128={ppl_sin_128:.3f}  (change {ppl_sin_128-ppl_sin_64:+.3f})")
print(f"rope      : ppl@64={ppl_rope_64:.3f}  ppl@128={ppl_rope_128:.3f}  (change {ppl_rope_128-ppl_rope_64:+.3f})")

plt.figure(figsize=(6, 4))
x = [64, 128]
plt.plot(x, [ppl_sin_64, ppl_sin_128], marker="o", label="sinusoidal")
plt.plot(x, [ppl_rope_64, ppl_rope_128], marker="o", label="RoPE")
plt.xlabel("maximum evaluation length")
plt.ylabel("held-out perplexity")
plt.title(f"Q3.5 length extrapolation ({device})")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

log_result("q3_length_extrapolation", {
    "sinusoidal": {"ppl_64": ppl_sin_64, "ppl_128": ppl_sin_128},
    "rope": {"ppl_64": ppl_rope_64, "ppl_128": ppl_rope_128},
})
'''

# ---------------------------------------------------------------------------
# Q3.6 -- frequency-band ablation
# ---------------------------------------------------------------------------
CELLS[67] = r'''# TODO 3.6: inference-only RoPE frequency-band ablation (baseline / freeze slow / freeze fast).
def set_rope_band(model, freeze):
    """freeze in {None, 'slow', 'fast'}; restores originals then zeroes a band's rotation."""
    for module in model.modules():
        if not hasattr(module, "rope_cos"):
            continue
        if not hasattr(module, "_orig_rope_cos"):
            module._orig_rope_cos = module.rope_cos.clone()
            module._orig_rope_sin = module.rope_sin.clone()
        module.rope_cos.copy_(module._orig_rope_cos)
        module.rope_sin.copy_(module._orig_rope_sin)
        if freeze is None:
            continue
        d = module.rope_cos.shape[-1]           # == d_head
        q = d // 4                               # quarter of the feature dim == half of the pairs
        # Split-half: pair i lives in channels (i, i + d/2). Fastest pairs are small i.
        if freeze == "fast":
            idxs = list(range(0, q)) + list(range(d // 2, d // 2 + q))
        else:                                    # slow = later pair indices
            idxs = list(range(q, d // 2)) + list(range(d // 2 + q, d))
        module.rope_cos[:, idxs] = 1.0
        module.rope_sin[:, idxs] = 0.0


rope_model_q3.eval()
set_rope_band(rope_model_q3, None)
baseline_rope_ppl = perplexity_of_texts(rope_model_q3, tokenizer, held_out, device, max_len=rope_cfg_q3.max_seq_len)
set_rope_band(rope_model_q3, "slow")
freeze_slowest_half_ppl = perplexity_of_texts(rope_model_q3, tokenizer, held_out, device, max_len=rope_cfg_q3.max_seq_len)
set_rope_band(rope_model_q3, "fast")
freeze_fastest_half_ppl = perplexity_of_texts(rope_model_q3, tokenizer, held_out, device, max_len=rope_cfg_q3.max_seq_len)
set_rope_band(rope_model_q3, None)   # restore original rotations

q3_frequency_ablation = {
    "baseline_rope_ppl": baseline_rope_ppl,
    "freeze_slowest_half_ppl": freeze_slowest_half_ppl,
    "freeze_fastest_half_ppl": freeze_fastest_half_ppl,
    "slow_hit": freeze_slowest_half_ppl - baseline_rope_ppl,
    "fast_hit": freeze_fastest_half_ppl - baseline_rope_ppl,
}
print(q3_frequency_ablation)

names = ["baseline", "freeze slow", "freeze fast"]
vals = [baseline_rope_ppl, freeze_slowest_half_ppl, freeze_fastest_half_ppl]
plt.figure(figsize=(6, 4))
bars = plt.bar(names, vals, color=["#4c72b0", "#c44e52", "#55a868"])
for b, v in zip(bars, vals):
    plt.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom")
plt.ylabel("held-out perplexity")
plt.title(f"Q3.6 RoPE frequency-band ablation ({device})")
plt.grid(alpha=0.3, axis="y")
plt.show()
log_result("q3_frequency_ablation", q3_frequency_ablation)
'''

# ---------------------------------------------------------------------------
# Q3.7 -- save Q3 artifacts
# ---------------------------------------------------------------------------
CELLS[70] = r'''# TODO 3.7: save the Q3 submission artifacts and log the major Q3 results.
metrics_q3 = {
    "sinusoidal_held_out_ppl": ppl_sin,
    "rope_held_out_ppl": ppl_rope,
    "sinusoidal_loss_curve": sin_run["loss_curve"],
    "rope_loss_curve": rope_run["loss_curve"],
    "length_extrapolation": {
        "sinusoidal": {"ppl_64": ppl_sin_64, "ppl_128": ppl_sin_128},
        "rope": {"ppl_64": ppl_rope_64, "ppl_128": ppl_rope_128},
    },
    "frequency_ablation": q3_frequency_ablation,
}
save_submission("submissions/q3", rope_model_q3,
                {"question": "q3", "smoke_test": SMOKE_TEST, **rope_cfg_q3.__dict__},
                metrics_q3, VOCAB_SIZE)
log_result("q3_length_extrapolation", metrics_q3["length_extrapolation"])
'''

# ---------------------------------------------------------------------------
# Q4.1 -- optim_muon.py
# ---------------------------------------------------------------------------
CELLS[73] = wf("optim_muon.py", read("optim_muon.py"))

# ---------------------------------------------------------------------------
# Q4.2 -- optimizer harness
# ---------------------------------------------------------------------------
CELLS[76] = r'''# TODO 4.2: implement the common optimizer training harness.
class _MuonAdamPair:
    """Minimal wrapper so a Muon+AdamW parameter split behaves like one optimizer."""
    def __init__(self, muon, adam):
        self.muon, self.adam = muon, adam

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.muon.step()
        self.adam.step()


def build_param_groups_for_muon(model):
    """Recommended split: Muon on hidden 2D weight matrices; AdamW on the rest
    (embeddings, output head, LayerNorm gains, biases, any 1D parameter)."""
    muon_params, adam_params, seen = [], [], set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_hidden_matrix = (p.ndim == 2 and name.endswith("weight")
                            and "tok_emb" not in name and "head" not in name)
        (muon_params if is_hidden_matrix else adam_params).append(p)
    return muon_params, adam_params


# Architecture carried forward from Q2 (best MHA/GQA/MQA) and Q3 (best positional scheme).
Q4_N_HEADS = Q2_N_HEADS
Q4_N_KV_HEADS = Q3_N_KV_HEADS
Q4_POS_EMB = "rope" if ppl_rope <= ppl_sin else "sinusoidal"
print(f"Q4 architecture: n_heads={Q4_N_HEADS}, n_kv_heads={Q4_N_KV_HEADS}, pos_emb={Q4_POS_EMB}")


def q4_config():
    return LMConfig(vocab_size=VOCAB_SIZE, d_model=MODEL_DIM, n_layers=MODEL_LAYERS,
                    n_heads=Q4_N_HEADS, n_kv_heads=Q4_N_KV_HEADS, d_ff=MODEL_FF,
                    max_seq_len=MODEL_SEQ_LEN, dropout=0.1, pos_emb_type=Q4_POS_EMB)


def make_optimizer(name, model, lr):
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    if name == "rmsprop":
        return torch.optim.RMSprop(model.parameters(), lr=lr)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    if name == "muon":
        muon_params, adam_params = build_param_groups_for_muon(model)
        return _MuonAdamPair(Muon(muon_params, lr=lr, momentum=0.95, ns_steps=5),
                             torch.optim.AdamW(adam_params, lr=lr, weight_decay=0.01))
    raise ValueError(f"unknown optimizer {name!r}")


def train_with_optimizer(optimizer_name, lr, steps=OPT_STEPS, seed=SEED, muon_scope="recommended"):
    """Build a fresh Q4 model, train it with `optimizer_name`, and record everything."""
    cfg4 = q4_config()
    reset_seed(seed)
    m = DecoderLM(cfg4).to(device)

    if optimizer_name == "muon" and muon_scope == "broader":
        # Broader variant: Muon on EVERY 2D matrix (incl. embeddings/head); AdamW on 1D.
        m2, d1 = [], []
        seen = set()
        for name, p in m.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            (m2 if p.ndim == 2 else d1).append(p)
        opt = _MuonAdamPair(Muon(m2, lr=lr, momentum=0.95, ns_steps=5),
                            torch.optim.AdamW(d1, lr=lr, weight_decay=0.01))
    else:
        opt = make_optimizer(optimizer_name, m, lr)

    ds = TokenDataset(train_ids, cfg4.max_seq_len)
    dl = DataLoader(ds, batch_size=TRAIN_BATCH_SIZE, shuffle=True, drop_last=True)
    m.train()
    losses, times = [], []
    t0 = time.time()
    step = 0
    while step < steps:
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            logits = m(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            losses.append(loss.item())
            times.append(time.time() - t0)
            if step >= steps:
                break
    ppl = perplexity_of_texts(m, tokenizer, held_out, device, max_len=cfg4.max_seq_len)
    return {"model": m, "cfg": cfg4, "loss_curve": losses, "time_curve": times,
            "held_out_ppl": ppl, "elapsed": time.time() - t0, "steps": steps, "lr": lr}
'''

# ---------------------------------------------------------------------------
# Q4.3 -- HPO
# ---------------------------------------------------------------------------
CELLS[78] = r'''# TODO 4.3: student-designed HPO for all four optimizers (learning-rate search).
# Search space (not prescribed): SGD/RMSProp/AdamW use log-spaced rates below;
# Muon's update is orthogonalized so it tolerates much larger learning rates.
Q4_LR_GRID = {
    "sgd":     [0.3, 0.1, 0.03],
    "rmsprop": [3e-3, 1e-3, 3e-4],
    "adamw":   [3e-3, 1e-3, 3e-4],
    "muon":    [0.05, 0.02, 0.005],
}

hpo_trials = {name: [] for name in Q4_LR_GRID}
best_runs = {}
for name, lrs in Q4_LR_GRID.items():
    for lr in lrs:
        try:
            run = train_with_optimizer(name, lr, steps=OPT_STEPS)
            rec = {"lr": lr, "held_out_ppl": run["held_out_ppl"], "elapsed": run["elapsed"]}
        except Exception as exc:                       # diverged run
            run = None
            rec = {"lr": lr, "held_out_ppl": float("inf"), "elapsed": None, "error": repr(exc)}
        hpo_trials[name].append(rec)
        print(f"{name:>8} lr={lr:<8g} held_out_ppl={rec['held_out_ppl']}")
        finite = (run is not None and rec["held_out_ppl"] == rec["held_out_ppl"]
                  and rec["held_out_ppl"] != float("inf"))
        if finite:
            if name not in best_runs or rec["held_out_ppl"] < best_runs[name]["rec"]["held_out_ppl"]:
                best_runs[name] = {"rec": rec, "run": run}

# Overall best model becomes the Q4 checkpoint.
best_optimizer = min(best_runs, key=lambda k: best_runs[k]["rec"]["held_out_ppl"])
best_model_q4 = best_runs[best_optimizer]["run"]["model"]
print(f"\nbest optimizer = {best_optimizer}  ppl = {best_runs[best_optimizer]['rec']['held_out_ppl']:.3f}")
'''

# ---------------------------------------------------------------------------
# Q4.4 -- convergence in steps and wall-clock
# ---------------------------------------------------------------------------
CELLS[80] = r'''# TODO 4.4: loss vs optimizer step and vs cumulative wall-clock time.
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for name, entry in best_runs.items():
    run = entry["run"]
    axes[0].plot(range(1, len(run["loss_curve"]) + 1), run["loss_curve"], label=name)
    axes[1].plot(run["time_curve"], run["loss_curve"], label=name)
axes[0].set_xlabel("optimizer step")
axes[0].set_ylabel("training loss")
axes[0].set_title("convergence vs steps")
axes[1].set_xlabel("cumulative wall-clock time (s)")
axes[1].set_ylabel("training loss")
axes[1].set_title(f"convergence vs time ({device})")
for ax in axes:
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Common loss threshold (stated): reached by all optimizers within the budget.
all_losses = [v for name in best_runs for v in best_runs[name]["run"]["loss_curve"]]
loss_threshold = round(max(min(r["loss_curve"]) for r in [best_runs[n]["run"] for n in best_runs]), 3)
print(f"common loss threshold = {loss_threshold}")
for name, entry in best_runs.items():
    run = entry["run"]
    hit_step = hit_time = None
    for s, (l, t) in enumerate(zip(run["loss_curve"], run["time_curve"]), start=1):
        if l <= loss_threshold:
            hit_step, hit_time = s, t
            break
    per_step = run["elapsed"] / run["steps"]
    print(f"{name:>8}: steps-to-threshold={hit_step}  time-to-threshold={hit_time}  "
          f"per-step={per_step*1000:.1f} ms")
'''

# ---------------------------------------------------------------------------
# Q4.5 -- LR sensitivity
# ---------------------------------------------------------------------------
CELLS[82] = r'''# TODO 4.5: tabulate learning-rate sensitivity from the HPO trials.
for name in ("sgd", "rmsprop", "adamw", "muon"):
    print(f"\n{name} learning-rate sensitivity:")
    for rec in hpo_trials[name]:
        print(f"  lr={rec['lr']:<8g} held_out_ppl={rec['held_out_ppl']}")
print("\nCompare the spread of held-out PPL across learning rates for SGD vs an adaptive "
      "optimizer (and Muon) and state which is more sensitive to a poorly chosen rate.")
'''

# ---------------------------------------------------------------------------
# Q4.6 -- Muon parameter-split experiment
# ---------------------------------------------------------------------------
CELLS[84] = r'''# TODO 4.6: recommended Muon split vs broader Muon-style application.
muon_lr = best_runs["muon"]["rec"]["lr"]
recommended_run = best_runs["muon"]["run"]
broader_run = train_with_optimizer("muon", muon_lr, steps=OPT_STEPS, muon_scope="broader")

print(f"recommended split (Muon hidden + AdamW rest): ppl={recommended_run['held_out_ppl']:.3f}")
print(f"broader Muon (all 2D matrices):               ppl={broader_run['held_out_ppl']:.3f}")
print(f"difference (broader - recommended): {broader_run['held_out_ppl'] - recommended_run['held_out_ppl']:+.3f}")

plt.figure(figsize=(7, 4))
plt.plot(recommended_run["loss_curve"], label="recommended split")
plt.plot(broader_run["loss_curve"], label="broader Muon")
plt.xlabel("optimizer step")
plt.ylabel("training loss")
plt.title(f"Q4.6 Muon parameter split ({device})")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
'''

# ---------------------------------------------------------------------------
# Q4.7 -- save Q4 artifacts
# ---------------------------------------------------------------------------
CELLS[87] = r'''# TODO 4.7: save the Q4 submission artifacts and HPO/best-run evidence.
def _trial_list(name):
    # Record every trial; NaN (a diverged run) is reported as +inf so the falsey
    # 'unfilled' value is never silently substituted for a real measurement.
    out = []
    for rec in hpo_trials[name]:
        ppl = rec["held_out_ppl"]
        if ppl != ppl:                  # NaN -> divergent
            ppl = float("inf")
        out.append({"lr": rec["lr"], "held_out_ppl": ppl})
    return out


metrics_q4 = {
    "per_optimizer_best_ppl": {k: best_runs[k]["rec"]["held_out_ppl"] for k in best_runs},
    "per_optimizer_loss_curves": {k: best_runs[k]["run"]["loss_curve"] for k in best_runs},
    "per_optimizer_time_curves": {k: best_runs[k]["run"]["time_curve"] for k in best_runs},
    "lr_sweep_results": {k: _trial_list(k) for k in hpo_trials},
}
save_submission("submissions/q4", best_model_q4,
                {"question": "q4", "smoke_test": SMOKE_TEST, "optimizer": best_optimizer,
                 **best_runs[best_optimizer]["run"]["cfg"].__dict__},
                metrics_q4, VOCAB_SIZE)
log_result("q4_per_optimizer_best_ppl", metrics_q4["per_optimizer_best_ppl"])
'''

# ---------------------------------------------------------------------------
# Q5.1 -- model_builtin.py
# ---------------------------------------------------------------------------
CELLS[90] = wf("model_builtin.py", read("model_builtin.py"))

# ---------------------------------------------------------------------------
# Q5.2 -- numerical attention equivalence
# ---------------------------------------------------------------------------
CELLS[93] = r'''# TODO 5.2: scratch vs nn.MultiheadAttention numerical equivalence check.
import inspect as _inspect

torch.manual_seed(787)
# Configure the scratch attention as standard MHA, no RoPE, zero dropout.
_attn_params = _inspect.signature(attention.CausalSelfAttention.__init__).parameters
_scratch_kwargs = dict(d_model=64, n_heads=8, max_seq_len=16, dropout=0.0)
if "n_kv_heads" in _attn_params:
    _scratch_kwargs["n_kv_heads"] = 8
if "use_rope" in _attn_params:
    _scratch_kwargs["use_rope"] = False
scratch = attention.CausalSelfAttention(**_scratch_kwargs).eval()

with torch.no_grad():
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        proj = getattr(scratch, name)
        proj.weight.normal_(0.0, 0.12)
        if proj.bias is not None:
            proj.bias.zero_()

builtin = nn.MultiheadAttention(64, 8, dropout=0.0, bias=False, batch_first=True).eval()
with torch.no_grad():
    builtin.in_proj_weight.copy_(torch.cat([scratch.q_proj.weight, scratch.k_proj.weight,
                                            scratch.v_proj.weight], dim=0))
    builtin.out_proj.weight.copy_(scratch.out_proj.weight)

correctness_max_abs_diff = 0.0
for T in (1, 7, 16):
    x = torch.randn(2, T, 64)
    blocked = torch.ones(T, T, dtype=torch.bool).triu(1)   # built-in: True = blocked
    with torch.no_grad():
        expected, _ = builtin(x, x, x, attn_mask=blocked, need_weights=False)
        actual = scratch(x)
    diff = (actual - expected).abs().max().item()
    correctness_max_abs_diff = max(correctness_max_abs_diff, diff)
    print(f"T={T:2d}: max |scratch - builtin| = {diff:.3e}")
print(f"overall max abs diff = {correctness_max_abs_diff:.3e} (target < 1e-3)")
'''

# ---------------------------------------------------------------------------
# Q5.3 -- numerical-match interpretation
# ---------------------------------------------------------------------------
CELLS[95] = r'''# TODO 5.3: report and interpret the identical-weight numerical comparison from Q5.2.
print(f"Q5.2 max absolute difference: {correctness_max_abs_diff:.3e}")
if correctness_max_abs_diff < 1e-3:
    print("Within floating-point noise: the two implementations agree under matched weights, "
          "mask semantics (inverted bool), scale, and Q/K/V ordering -- so there is no "
          "correctness mismatch to correct.")
else:
    print("Larger than expected -- check weight layout (Q,K,V order), mask convention, "
          "head reshaping, and scaling before trusting any timing comparison.")
'''

# ---------------------------------------------------------------------------
# Q5.4 A -- matched built-in vs scratch training
# ---------------------------------------------------------------------------
CELLS[97] = r'''# TODO 5.4 A: train and benchmark the built-in standard-MHA + sinusoidal model vs the scratch one.
def train_builtin(cfg_b, steps=TRAIN_STEPS, lr=3e-4, seed=SEED):
    from torch.utils.data import DataLoader as _DL
    reset_seed(seed)
    m = BuiltinDecoderLM(cfg_b).to(device)
    ds = TokenDataset(train_ids, cfg_b.max_seq_len)
    dl = _DL(ds, batch_size=TRAIN_BATCH_SIZE, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    m.train()
    losses = []
    t0 = time.time()
    step = 0
    while step < steps:
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(m(x).reshape(-1, cfg_b.vocab_size), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            step += 1
            if step >= steps:
                break
    elapsed = time.time() - t0
    ppl = perplexity_of_texts(m, tokenizer, held_out, device, max_len=cfg_b.max_seq_len)
    return m, losses, elapsed, ppl


# Match a scratch standard-MHA + sinusoidal model of the same size.
Q5_N_HEADS = Q2_N_HEADS
scratch_cfg = LMConfig(vocab_size=VOCAB_SIZE, d_model=MODEL_DIM, n_layers=MODEL_LAYERS,
                       n_heads=Q5_N_HEADS, n_kv_heads=Q5_N_HEADS, d_ff=MODEL_FF,
                       max_seq_len=MODEL_SEQ_LEN, dropout=0.1, pos_emb_type="sinusoidal")
builtin_cfg = BuiltinLMConfig(vocab_size=VOCAB_SIZE, d_model=MODEL_DIM, n_layers=MODEL_LAYERS,
                              n_heads=Q5_N_HEADS, d_ff=MODEL_FF, max_seq_len=MODEL_SEQ_LEN,
                              dropout=0.1, norm_first=False)

scratch_run = train_lm(scratch_cfg, TRAIN_STEPS, lr=3e-4)
builtin_model, builtin_losses, builtin_elapsed, builtin_ppl = train_builtin(builtin_cfg, TRAIN_STEPS)
scratch_ppl = perplexity_of_texts(scratch_run["model"], tokenizer, held_out, device, max_len=scratch_cfg.max_seq_len)
builtin_seconds_per_step = builtin_elapsed / TRAIN_STEPS
scratch_seconds_per_step = scratch_run["elapsed"] / TRAIN_STEPS

print(f"scratch:  params={count_parameters(scratch_run['model']):,}  ppl={scratch_ppl:.3f}  "
      f"{scratch_seconds_per_step*1000:.1f} ms/step")
print(f"built-in: params={count_parameters(builtin_model):,}  ppl={builtin_ppl:.3f}  "
      f"{builtin_seconds_per_step*1000:.1f} ms/step  ({device})")
'''

# ---------------------------------------------------------------------------
# Q5.4 B -- architecture-side comparisons with the built-in API
# ---------------------------------------------------------------------------
CELLS[98] = r'''# TODO 5.4 B: architecture-side comparisons from Q2/Q3 to the extent the built-in API supports.
# nn.MultiheadAttention has no n_kv_heads argument (so GQA/MQA are not directly
# expressible) and no RoPE support (which lives inside q/k), so the honest comparison is:
#   * built-in standard MHA + sinusoidal  (directly supported)
#   * from-scratch GQA/MQA and RoPE       (documented workaround required)
print("Directly supported by nn.TransformerEncoderLayer / nn.MultiheadAttention: "
      "MHA + additive sinusoidal positions (already compared in Q5.4 A).")
print("NOT directly expressible: GQA/MQA (shared KV heads) and RoPE (q/k rotation).")
print("Workaround used for an approximate GQA/MQA inside the built-in block: keep query heads "
      "and give the KV projection a single shared head by running the layer with the KV cache, "
      "which is not supported by the high-level API -- hence the from-scratch implementation is "
      "retained for those variants. No silent substitution is made.")
'''

# ---------------------------------------------------------------------------
# Q5.5 -- GQA/RoPE limitation or workaround
# ---------------------------------------------------------------------------
CELLS[100] = r'''# TODO 5.5: document built-in API support/limitations for GQA/MQA and RoPE.
limitations = {
    "MHA + sinusoidal": "Fully supported: nn.TransformerEncoderLayer(batch_first=True) + causal mask.",
    "GQA": "Not natively supported: nn.MultiheadAttention has a single KV head count = n_heads.",
    "MQA": "Not natively supported for the same reason (no n_kv_heads argument).",
    "RoPE": "Not natively supported: there is no hook to rotate q/k before the attention score.",
}
for k, v in limitations.items():
    print(f"  {k:>18s}: {v}")
print("\nWorkaround: for GQA/MQA and RoPE we keep the from-scratch attention module; the built-in "
      "path is compared only for the configuration it can express exactly (MHA + sinusoidal). "
      "This limitation is kept visible when interpreting every Q5 number.")
'''

# ---------------------------------------------------------------------------
# Q5.6 -- retrofitting modern attention
# ---------------------------------------------------------------------------
CELLS[102] = r'''# TODO 5.6: how naturally GQA/MQA and RoPE fit the high-level PyTorch API.
print("Ease of retrofitting inside the built-in Transformer setup:")
print("  - RoPE: moderate effort -- it must run inside attention (on q and k). With the built-in "
      "layer there is no place to inject it, so you either subclass/replace the attention or "
      "post-process via hooks, which fights the fused path.")
print("  - GQA/MQA: hard -- the built-in module ties the KV head count to n_heads, so you cannot "
      "express grouped KV sharing without a custom projection + attention.")
print("  - Additive/sinusoidal positions: trivial -- just add the table to the embeddings.")
print("\nThis is why modern LLM implementations keep custom attention modules (RoPE, GQA/MQA, "
      "KV-cache control) even when nn.Transformer* blocks are available.")
'''

# ---------------------------------------------------------------------------
# Q5.7 -- speed and size benchmark
# ---------------------------------------------------------------------------
CELLS[104] = r'''# TODO 5.7: benchmark fresh, matched-size scratch and built-in models.
print(f"device: {device}")
print(f"scratch  params={count_parameters(scratch_run['model']):,}  "
      f"{scratch_seconds_per_step*1000:.2f} ms/step (total {scratch_run['elapsed']:.1f}s)")
print(f"built-in params={count_parameters(builtin_model):,}  "
      f"{builtin_seconds_per_step*1000:.2f} ms/step (total {builtin_elapsed:.1f}s)")
speedup = scratch_seconds_per_step / builtin_seconds_per_step
print(f"built-in / scratch step-time ratio = {speedup:.2f}x")
print("Interpret any difference in light of the possibility of optimised/fused kernels inside "
      "the built-in path; report the device and state that the comparison is per-step at equal size.")
'''

# ---------------------------------------------------------------------------
# Q5.8 -- save Q5 artifacts
# ---------------------------------------------------------------------------
CELLS[106] = r'''# TODO 5.8: save the Q5 submission artifacts and log the matched-comparison evidence.
metrics_q5 = {
    "correctness_max_abs_diff": correctness_max_abs_diff,
    "builtin_held_out_ppl": builtin_ppl,
    "scratch_held_out_ppl": scratch_ppl,
    "builtin_seconds_per_step": builtin_seconds_per_step,
    "scratch_seconds_per_step": scratch_seconds_per_step,
}
save_submission("submissions/q5", builtin_model,
                {"question": "q5", "smoke_test": SMOKE_TEST, **builtin_cfg.__dict__},
                metrics_q5, VOCAB_SIZE)
log_result("q5_correctness_max_abs_diff", correctness_max_abs_diff)
log_result("q5_comparison", {"builtin_ppl": builtin_ppl, "scratch_ppl": scratch_ppl,
                             "builtin_sec_per_step": builtin_seconds_per_step,
                             "scratch_sec_per_step": scratch_seconds_per_step})
'''

# ---------------------------------------------------------------------------
# Written answers (markdown)
# ---------------------------------------------------------------------------
CELLS[4] = r'''# 3. LLM Usage Declaration

It is permitted to use Large Language Models (LLMs) **only for understanding concepts, ideation, and creating initial code stubs**.  
Using an LLM to **completely solve the assignment is not allowed**.  

Even if an LLM is used for the permitted purposes, you **must be able to clearly explain the solution without any LLM assistance during the viva**, if called.

---

## Q1. **Which Large Language Model (LLM) did you use to complete this assignment?**

> **«FILL IN»** — e.g. _DeepSeek V4.1 Flash (via the Codebuff/Freebuff coding agent), used to draft and debug code._  
> Replace with the models you actually used.

---

## Q2. **In which questions did you use the LLM, and how did it help you?**  
(You may extend this table by adding more rows if needed.)

| Question Number / Sub-part | Used LLM? (Yes/No) | Purpose of Using LLM (e.g., ideation, explanation, code stub, grammar) | Brief Description of LLM Contribution |
|----------------------------|--------------------|------------------------------------------------------------------------|-------------------------------------|
| Q1                         | «FILL IN»          | «FILL IN»                                                              | «FILL IN»                           |
| Q2                         | «FILL IN»          | «FILL IN»                                                              | «FILL IN»                           |
| Q3                         | «FILL IN»          | «FILL IN»                                                              | «FILL IN»                           |
| Q4                         | «FILL IN»          | «FILL IN»                                                              | «FILL IN»                           |
| Q5                         | «FILL IN»          | «FILL IN»                                                              | «FILL IN»                           |

---

## Q3. **Did you refer to any other sources or websites apart from the LLM and lecture slides?**  

If yes, please mention the source(s) clearly:
> «FILL IN» — e.g. research papers (RoPE: Su et al. 2021; MLA: DeepSeek-V2; Muon: Jordan et al.), 
> the PyTorch documentation for `nn.Transformer*`/`nn.MultiheadAttention`, and the course lecture slides.

---

## Q4. **Apart from using any LLM, what was your own contribution while solving this assignment?**  

Briefly describe:
- Your understanding of the concepts  
- The reasoning you applied  
- Any implementation or analysis done independently  

> «FILL IN» — describe (i) reusing and adapting your Assignment-1 BPE tokenizer, (ii) implementing the
> attention, RoPE, Muon and built-in models and the training/HPO harnesses, (iii) designing the probe set,
> the HPO search spaces and reading the experimental results. **Be truthful — you must be able to explain
> every part of this notebook in the viva and you must edit this section to reflect what you actually did.**
'''

CELLS[108] = r'''## Final Synthesis [40 Marks]

**«DRAFT — replace every `«...»` with the numbers you measure once the full (`SMOKE_TEST = False`) run has completed.»**

Across the controlled experiments, three single-component changes were compared on the *same*
tokenizer, data split and training budget:

1. **Attention variant (Q2).** Held-out perplexity went «mha_ppl» (MHA) → «gqa_ppl» (GQA) →
   «mqa_ppl» (MQA), while the theoretical FP32 KV cache fell from «mha_cache» B/token to
   «mqa_cache» B/token. MLA reached «mla_ppl» at a cache of «mla_cache» B/token.
   The quality cost of sharing KV heads was «small/large», and the Q2.6 dialogue-vs-narration
   gaps were «mqa_dialog_gap» / «mqa_narr_gap», so the data «supported/contradicted» the idea that
   dialogue is affected differently.

2. **Positional encoding (Q3).** RoPE gave «rope_ppl» versus «sin_ppl» for sinusoidal PE
   (Δ «delta»). On length extrapolation the sinusoidal model's perplexity changed by
   «sin_change» from `max_len=64` to `128`, versus «rope_change» for RoPE. Freezing the
   «slow/fast» frequency band changed perplexity most, indicating the model relies more on the
   «slow/fast» frequencies.

3. **Optimizer (Q4).** Best held-out perplexity was «sgd_ppl» (SGD), «rmsprop_ppl» (RMSProp),
   «adamw_ppl» (AdamW) and «muon_ppl» (Muon). By wall-clock time the ordering was «ranking»,
   which differs from the ordering by steps because the per-step cost differed by «x» («explain»).

**Largest single effect.** The single controlled change with the largest measured held-out
perplexity effect was «which change», at «effect size». This «matched / did not match» my
expectation; the most surprising observation was «surprise».

**Caveats.** All models are ≤ 50M parameters and were trained under a deliberately small budget,
so absolute perplexities are high and some gaps are within run-to-run noise. The built-in
PyTorch path (Q5) can only express MHA + sinusoidal positions directly; GQA/MQA and RoPE required
the from-scratch module, so those comparisons are cross-implementation.
'''

# ---------------------------------------------------------------------------
# Insert a status / compute notes cell near the top
# ---------------------------------------------------------------------------
STATUS_CELL = {
    "cell_type": "markdown",
    "id": "a3q-status-notes",
    "metadata": {},
    "source": [
        "## Implementation status, compute notes, and how to finish this submission\n",
        "\n",
        "**Every code cell in this notebook is fully implemented.** Running it is left to the\n",
        "student. The following parts are **compute-intensive and were intentionally left\n",
        "un-executed** (expected to exceed ~30 minutes on a laptop):\n",
        "\n",
        "1. **`a1_tokenizer` training** (Section 0.2) — BPE training to `vocab_size=8000` over the\n",
        "   full corpus is the single heaviest step.\n",
        "2. **All model training runs** with `SMOKE_TEST = False` — Q1 baseline + scaling ablation\n",
        "   + PPL-vs-tokens run, Q2 four variants, Q3 the sinusoidal/RoPE pairs, Q4 the HPO sweep\n",
        "   (4 optimizers × several learning rates), and Q5 the built-in vs scratch pair.\n",
        "\n",
        "**To produce the final submission:** set `SMOKE_TEST = False` in the setup cell, run the\n",
        "notebook top-to-bottom on the full corpus, then fill in every `«FILL IN»` / `«...»`\n",
        "marker in the written-answer cells (LLM declaration, per-question analysis notes, and the\n",
        "final synthesis) from the printed results. All `metrics.json` / `analysis_log.json`\n",
        "values are produced automatically by the `save_submission(...)` / `log_result(...)` calls.\n",
        "\n",
        "**Result-dependent placeholders** are deliberately written as `«...»` so they are easy to\n",
        "find (search the notebook for `«`). No numeric result has been fabricated.\n",
    ],
}


# Original cell index -> notebook cell id (stable across insertions).
IDS = {
    4: "a3q-llm-declaration-a1", 13: "27e8915c", 17: "3175e597", 19: "8ef5fbfe",
    22: "c50760ee", 24: "q1-4-code-final", 26: "8ac85f97", 28: "c01f4da2", 30: "343de0b3",
    32: "0ec95cb7", 34: "b0f5504a", 36: "b64f0293", 39: "4202f56a", 41: "b3ce8243",
    44: "4a2cf918", 46: "1d6b31a0", 48: "0b386613", 50: "6037632f", 52: "62d69db9",
    55: "0db808f0", 57: "a05d7a36", 58: "f099a84c", 61: "e55b55f8", 63: "96a23d99",
    65: "a0ee2273", 67: "2c500560", 70: "1fd0c2fb", 73: "62d70bd7", 76: "7720607f",
    78: "eee9b90c", 80: "a0f97876", 82: "33951eee", 84: "c65dda4d", 87: "7fbbae03",
    90: "91a9bd9b", 93: "ae3af70e", 95: "1dd684f7", 97: "bdb1e285", 98: "f01966d3",
    100: "8e3c00b3", 102: "7b53ea0e", 104: "2972b484", 106: "78b166d4", 108: "final-answer",
}


def to_source(text):
    lines = text.split("\n")
    return [ln + "\n" for ln in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def main():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cells = nb["cells"]
    by_id = {c.get("id"): c for c in cells}
    for idx, src in CELLS.items():
        # Mark the leading "# TODO x.y:" instruction comment as implemented so no
        # unfilled TODO marker is left on an implemented cell.
        if src.lstrip().startswith("# TODO"):
            lines = src.split("\n")
            lines[0] = lines[0].replace("# TODO", "#", 1)
            src = "\n".join(lines)
        by_id[IDS[idx]]["source"] = to_source(src)

    # Drop any previously inserted status cell(s), then re-insert exactly one after
    # the "Submission ZIP Structure" markdown cell (idempotent).
    cells[:] = [c for c in cells
                if c.get("id") != "a3q-status-notes"
                and c.get("metadata", {}).get("id") != "a3q-status-notes"]
    insert_at = next(i for i, c in enumerate(cells) if c.get("id") == "d0320e79") + 1
    new_cell = dict(STATUS_CELL)
    new_cell["source"] = to_source("".join(STATUS_CELL["source"]))
    cells.insert(insert_at, new_cell)

    out = json.dumps(nb, indent=1, ensure_ascii=False)
    NB.write_text(out, encoding="utf-8")
    (ROOT / "notebook.ipynb").write_text(out, encoding="utf-8")
    print("Wrote", NB, "and", ROOT / "notebook.ipynb")
    print("Edited cells:", [IDS[i] for i in sorted(CELLS)])
    print("Total cells now:", len(cells))


if __name__ == "__main__":
    main()
