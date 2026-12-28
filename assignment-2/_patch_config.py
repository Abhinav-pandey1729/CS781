"""Configure the training budget of `CS781_Assignment2 copy.ipynb`.

Chosen budget (see the notebook report / chat summary):
  * Q1 (GoEmotions, 70k comments)              : unchanged, full data.
  * Q2-Q4 machine translation                  : 200,000 of the 1,659,083 training pairs,
                                                 drawn as a fixed, seed-shuffled slice so
                                                 every MT model in the notebook sees the
                                                 identical training data.
  * Exploratory "advanced evaluation" extras    : kept, but the two *training* extras
    (teacher-forcing sweep, source-reversal control) run on a fixed 60,000-pair slice.
    The source-reversal experiment also gains a matched natural-order control trained on
    exactly the same pairs/epochs, which is what makes the reversal comparison fair.

Every patched block is asserted to match exactly once, and all code cells are re-parsed
after the patch.
"""
import ast
import json
import re

PATH = "CS781_Assignment2 copy.ipynb"

PATCHES = [
    # ------------------------------------------------------------------ cell 118
    (118,
     """N_DEBUG = None      # e.g. N_DEBUG = 4000 for a fast smoke-test run

train_dataset = TranslationDataset(mt_raw["train"] if N_DEBUG is None else mt_raw["train"].select(range(N_DEBUG)))
""",
     """# --- Training-set size knob ---------------------------------------------------
# The full English-Hindi training split holds 1,659,083 sentence pairs and the notebook
# trains ~20 MT models across Q2-Q4 (baselines, teacher forcing, scheduled sampling, the
# exploration sweeps, the attention models and the Q4 scratch/native reruns).  Training
# all of them on the whole corpus for the configured number of epochs is a 1-2 day GPU
# job, so the working configuration uses a fixed 200,000-pair slice of the *shuffled*
# training split: every model therefore sees exactly the same data and the whole
# notebook fits in one ~8-12 h Colab/Kaggle GPU session (checkpoints let it resume).
#   N_TRAIN_MT = None    -> train on all 1,659,083 pairs (maximum quality)
#   N_TRAIN_MT = 200_000 -> default working configuration
#   N_TRAIN_MT = 6_000   -> quick smoke test
N_TRAIN_MT = 200_000

_mt_train_split = mt_raw["train"].shuffle(seed=SEED)          # seeded, so it is reproducible
if N_TRAIN_MT is not None:
    _mt_train_split = _mt_train_split.select(range(min(N_TRAIN_MT, len(_mt_train_split))))
print(f"MT training pairs in use: {len(_mt_train_split):,}")

train_dataset = TranslationDataset(_mt_train_split)
"""),
    # ------------------------------------------------------------------ cell 165
    (165,
     """E1_EPOCHS = 4
tf_ratios = [1.0, 0.7, 0.3]
""",
     """E1_EPOCHS = 4
# This sweep retrains one full model per teacher-forcing probability, so it runs on a
# fixed 60,000-pair slice of the (already shuffled) training split.  Every ratio sees the
# identical pairs, so the comparison isolates the teacher-forcing probability alone.
E1_SUBSET_N = 60_000
_e1_subset = _mt_train_split.select(range(min(E1_SUBSET_N, len(_mt_train_split))))
tf_sweep_loader = DataLoader(TranslationDataset(_e1_subset), batch_size=BATCH_SIZE, shuffle=True)

tf_ratios = [1.0, 0.7, 0.3]
"""),
    (165,
     """    tf_sweep_histories[ratio] = train_seq2seq(
        _model, train_loader, val_loader, epochs=E1_EPOCHS, lr=0.001,
        tf_ratio=ratio, tag=f"Seq2Seq-TFsweep-{ratio}", resume=True,
    )
""",
     """    tf_sweep_histories[ratio] = train_seq2seq(
        _model, tf_sweep_loader, val_loader, epochs=E1_EPOCHS, lr=0.001,
        tf_ratio=ratio, tag=f"Seq2Seq-TFsweep-{ratio}", resume=True,
    )
"""),
    # ------------------------------------------------------------------ cell 169
    (169,
     """E2_EPOCHS = 4
rev_train = TranslationDatasetReversed(mt_raw["train"] if N_DEBUG is None else mt_raw["train"].select(range(N_DEBUG)))
rev_test = TranslationDatasetReversed(mt_raw["test"])
rev_train_loader = DataLoader(rev_train, batch_size=BATCH_SIZE, shuffle=True)
rev_test_loader = DataLoader(rev_test, batch_size=BATCH_SIZE, shuffle=False)
""",
     """E2_EPOCHS = 4
# This control experiment trains two extra models, so it uses a fixed 60,000-pair slice of
# the (already shuffled) training split.  BOTH source orders are trained on exactly the
# same pairs, with the same architecture and the same epoch budget -- that matched
# natural-order control is what makes the reversal comparison meaningful, instead of
# comparing a small-data run against the full-budget Q2 baseline.
E2_SUBSET_N = 60_000
_e2_subset = _mt_train_split.select(range(min(E2_SUBSET_N, len(_mt_train_split))))

rev_train = TranslationDatasetReversed(_e2_subset)
nat_train = TranslationDataset(_e2_subset)                 # matched natural-order control
rev_test = TranslationDatasetReversed(mt_raw["test"])
rev_train_loader = DataLoader(rev_train, batch_size=BATCH_SIZE, shuffle=True)
nat_train_loader = DataLoader(nat_train, batch_size=BATCH_SIZE, shuffle=True)
rev_test_loader = DataLoader(rev_test, batch_size=BATCH_SIZE, shuffle=False)
"""),
    (169,
     """seq2seq_reversed = build_plain_seq2seq_for_strategy()
hist_reversed = train_seq2seq(seq2seq_reversed, rev_train_loader, val_loader, epochs=E2_EPOCHS,
                              lr=0.001, tf_ratio=0.7, tag="Seq2Seq-ReversedSrc", resume=True)
bleu_reversed, rev_hyps, rev_refs = evaluate_bleu_score(seq2seq_reversed, rev_test_loader)

print("=" * 78)
print("E2 — source reversal vs. natural source order (same bidirectional encoder)")
print("=" * 78)
print(f"BLEU, natural source order : {test_bleu:.2f}")
print(f"BLEU, reversed source order: {bleu_reversed:.2f}")
print(f"Delta                      : {bleu_reversed - test_bleu:+.2f}")
""",
     """# (a) matched natural-order control on the very same training pairs
seq2seq_nat_subset = build_plain_seq2seq_for_strategy()
hist_nat_subset = train_seq2seq(seq2seq_nat_subset, nat_train_loader, val_loader, epochs=E2_EPOCHS,
                                lr=0.001, tf_ratio=0.7, tag="Seq2Seq-NaturalSrc-E2subset", resume=True)
bleu_nat_subset, _, _ = evaluate_bleu_score(seq2seq_nat_subset, test_loader)

# (b) reversed source order, identical pairs / architecture / epoch budget
seq2seq_reversed = build_plain_seq2seq_for_strategy()
hist_reversed = train_seq2seq(seq2seq_reversed, rev_train_loader, val_loader, epochs=E2_EPOCHS,
                              lr=0.001, tf_ratio=0.7, tag="Seq2Seq-ReversedSrc", resume=True)
bleu_reversed, rev_hyps, rev_refs = evaluate_bleu_score(seq2seq_reversed, rev_test_loader)

print("=" * 78)
print("E2 — source reversal vs. natural source order (same bidirectional encoder)")
print("=" * 78)
print(f"Training subset            : {len(nat_train):,} pairs (identical for both runs)")
print(f"BLEU, natural source order : {bleu_nat_subset:.2f}   (matched subset control)")
print(f"BLEU, reversed source order: {bleu_reversed:.2f}")
print(f"Delta (reversed - natural) : {bleu_reversed - bleu_nat_subset:+.2f}")
print(f"Reference: full-budget Q2 baseline (natural order, {len(train_dataset):,} pairs) = {test_bleu:.2f}")
"""),
]

nb = json.load(open(PATH, encoding="utf-8"))
for idx, old, new in PATCHES:
    src = "".join(nb["cells"][idx]["source"])
    hits = src.count(old)
    if hits != 1:
        raise SystemExit(f"cell {idx}: expected exactly 1 match, found {hits} for:\n{old!r}")
    nb["cells"][idx]["source"] = src.replace(old, new).splitlines(keepends=True)

json.dump(nb, open(PATH, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"applied {len(PATCHES)} configuration patches to {PATH}")

for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    code = "".join(cell["source"])
    if not code.strip():
        continue
    probe = "\n".join(re.sub(r"^\s*[!%].*$", "pass", ln) for ln in code.split("\n"))
    try:
        ast.parse(probe)
    except SyntaxError as exc:
        raise SystemExit(f"SYNTAX ERROR in cell {i}: {exc}")
print("all code cells parse OK")
