"""Build a scratch copy of the assignment notebook with reduced training config.

The submitted notebook is left untouched at full scale; this copy only shrinks
data volume / epoch counts so the whole notebook can be executed end-to-end on
a CPU-only laptop to catch real runtime errors.
"""
import json, os, shutil, sys

SRC = "CS781_Assignment2 copy.ipynb"
OUTDIR = ".fastrun"
DST = os.path.join(OUTDIR, "CS781_A2_fastrun.ipynb")

# (exact source substring present in the notebook) -> (replacement)
PATCHES = [
    # ---- setup: no interactive prompt in a headless run (public course repo) ----
    ('    hf_token = getpass("Enter your Hugging Face access token (hf_...): ")',
     '    hf_token = None   # fastrun: public repo, no credentials needed'),
    # ---- Q1: GoEmotions volume + epochs ----
    ('train_ds = filtered["train"].shuffle(seed=SEED)',
     'train_ds = filtered["train"].shuffle(seed=SEED).select(range(12000))'),
    ('val_ds   = filtered["validation"].shuffle(seed=SEED)',
     'val_ds   = filtered["validation"].shuffle(seed=SEED).select(range(3000))'),
    ('test_ds  = filtered["test"].shuffle(seed=SEED)',
     'test_ds  = filtered["test"].shuffle(seed=SEED).select(range(2000))'),
    ("EPOCHS = 4", "EPOCHS = 2"),
    ("E1_MODEL_EPOCHS = 4", "E1_MODEL_EPOCHS = 2"),
    ("E2_MODEL_EPOCHS = 4", "E2_MODEL_EPOCHS = 1"),
    # ---- Q2/Q3: MT volume + epochs + evaluation slices ----
    ("N_TRAIN_MT = 200_000", "N_TRAIN_MT = 6000"),
    ("E1_SUBSET_N = 60_000", "E1_SUBSET_N = 2000"),
    ("E2_SUBSET_N = 60_000", "E2_SUBSET_N = 2000"),
    ('test_dataset = TranslationDataset(mt_raw["test"])',
     'test_dataset = TranslationDataset(mt_raw["test"].select(range(400)))'),
    ("MT_EPOCHS = 12", "MT_EPOCHS = 3"),
    ("STRATEGY_TRAINING_EPOCHS = 4", "STRATEGY_TRAINING_EPOCHS = 2"),
    ("E1_EPOCHS = 4", "E1_EPOCHS = 1"),
    ("E2_EPOCHS = 4", "E2_EPOCHS = 1"),
    ("ATTN_EPOCHS = MT_EPOCHS", "ATTN_EPOCHS = 2"),
    ("range(min(120, len(test_dataset)))", "range(min(40, len(test_dataset)))"),
    ("E3_SUBSET_SIZE = 100", "E3_SUBSET_SIZE = 30"),
    # ---- Q4: native/custom reruns + benchmarks ----
    ("Q4_NATIVE_EPOCHS = 4", "Q4_NATIVE_EPOCHS = 1"),
    ("E2_BENCH_EXAMPLES = 1500", "E2_BENCH_EXAMPLES = 300"),
    # ---- final verification cell: keep inference tractable on CPU ----
    ("mt_data = load_mt_from_hf()", "mt_data = load_mt_from_hf()[:40]"),
    ("emotion_data = load_emotion_from_hf()", "emotion_data = load_emotion_from_hf()[:300]"),
]

os.makedirs(OUTDIR, exist_ok=True)
nb = json.load(open(SRC, encoding="utf-8"))

applied, missing = 0, []
for old, new in PATCHES:
    hit = False
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if old in src:
            cell["source"] = src.replace(old, new).splitlines(keepends=True)
            hit = applied = applied + 1
            break
    if not hit:
        missing.append(old)

if missing:
    sys.exit("PATCHES NOT FOUND (aborting):\n  " + "\n  ".join(missing))

json.dump(nb, open(DST, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"wrote {DST} with {applied} config patches applied")
