"""Two final touches to `CS781_Assignment2 copy.ipynb`.

1. Markdown cell 170 (the written answer to the E2 source-reversal question) asserted a
   pre-baked conclusion ("the delta should be within noise of zero") that the *fixed*
   experiment contradicts: reversing only the real words makes the reverse GRU consume
   the sentence in natural order, so the mechanism Sutskever et al. describe survives a
   bidirectional encoder.  The reasoning and the "Observed" paragraph are rewritten so
   the text matches the implementation and asks for the student's own numbers.

2. A final cell is appended that builds the outer submission archive
   `CS781-A2-[Firstname]-[Lastname]-[Rollno].zip`, which the submission guidelines
   require to contain both this notebook and the auto-generated `CS781-A2-230040.zip`.
   Appending keeps every existing cell index unchanged.
"""
import ast
import json
import re

PATH = "CS781_Assignment2 copy.ipynb"

OLD_EXPECTATION = (
    'In other words, the backward pass already provides the "short dependency from the sentence start to the decoder" '
    'that reversal was invented to create, and the bridge mixes it with the forward summary. Reversing the tokens would '
    'therefore only swap the roles of the two directions; it should yield **little or no BLEU improvement**, and it could '
    'even hurt slightly, because (i) the forward GRU\'s final state no longer summarises "the end of the English sentence", '
    'which is informative about *when to stop*, and (ii) the pretrained-like word-order prior that the model extracts '
    '(SVO clause templates) is destroyed for both directions at once.'
)

NEW_EXPECTATION = (
    'In other words, the backward GRU ends on the *first* source word, so the bridge already carries a signal about where '
    'the sentence starts. The naive conclusion would therefore be "reversal is a no-op here" — but that argument only '
    'holds if the padding is reversed along with the words, which is *not* what `TranslationDatasetReversed` does, and '
    'that distinction decides the experiment. With only the real words reversed (the `<pad>` tail stays at the end), the '
    'reverse GRU walks positions $n-1, n-2, \\dots, 0$, i.e. it consumes $w_1, w_2, \\dots, w_n$ — the sentence *in natural '
    'left-to-right order* — and its final state, the one folded into the bridge, is then a forward summary of the source '
    'rather than a summary that begins after a long run of padding steps. Reversal is therefore **not** redundant for a '
    'bidirectional encoder: it should still pull the decoder\'s initial state towards the beginning of the sentence, so a '
    '**positive** delta is expected, which is also the direction Sutskever et al. report.'
)

OLD_OBSERVED = (
    '**Observed.** The cell prints BLEU for natural order vs. reversed order, and the delta between them. In a '
    'bidirectional encoder run, the delta is expected to be within noise of zero (a small negative or small positive '
    'value, not a large gain). This is the pedagogical point of the experiment: **reversal is a workaround for a '
    'unidirectional encoder\'s short-term-memory limit, not a general-purpose trick.** Once the encoder is bidirectional, '
    'the mechanism the trick exploits is already present, so there is nothing left for the trick to fix. The remaining '
    'gap to the reference translations must be attacked with attention (Question 3), not with input reordering.'
)

NEW_OBSERVED = (
    '**Observed.** The cell prints the reversed-source BLEU next to a **matched natural-order control** — identical '
    'training pairs, identical architecture, identical epoch budget — and the delta between them, with the full-budget Q2 '
    'baseline shown only for reference. *Quote your own numbers here* (from the 60,000-pair / 4-epoch run) and say '
    'whether reversal closed any part of the gap to the reference translations. The pedagogical point: reversal is a '
    'workaround for a *decoder that has to be told where the source sentence begins*, and it keeps helping for as long as '
    'the single bridge state is the decoder\'s only view of the source. What removes that dependency is not reordering '
    'but **attention** (Question 3), which lets the decoder look at every encoder position instead of one summary vector.'
)

OLD_BULLET = (
    '* **Bidirectional Encoder Context**: Retrains a fresh encoder-decoder model on the reversed data loaders to evaluate '
    'whether source reversal still provides tangible gains when the encoder is *already* bidirectional.'
)
NEW_BULLET = (
    '* **Bidirectional Encoder Context**: Retrains a fresh encoder-decoder model on the reversed data loaders, *plus a '
    'matched natural-order control trained on exactly the same pairs, architecture and epoch budget*, so that the '
    'comparison isolates the effect of source order and nothing else.'
)

nb = json.load(open(PATH, encoding="utf-8"))

# ---------------------------------------------------------------- markdown edits
for cell_idx, old, new in [
    (170, OLD_EXPECTATION, NEW_EXPECTATION),
    (170, OLD_OBSERVED, NEW_OBSERVED),
    (168, OLD_BULLET, NEW_BULLET),
]:
    src = "".join(nb["cells"][cell_idx]["source"])
    if src.count(old) != 1:
        raise SystemExit(f"cell {cell_idx}: expected 1 match, found {src.count(old)} for:\n{old[:120]!r}")
    nb["cells"][cell_idx]["source"] = src.replace(old, new).splitlines(keepends=True)

# ---------------------------------------------------------------- appended cell
PACKAGING_SOURCE = '''# ==============================================================================
# Final Submission Packaging: CS781-A2-[Firstname]-[Lastname]-[Rollno].zip
# ==============================================================================
# The cell above produced the *inner* archive (CS781-A2-230040.zip) that holds every
# checkpoint, the exported model_defs.py and the vocabulary/manifest JSONs.  The
# submission guidelines additionally require ONE outer archive, named
# CS781-A2-[Firstname]-[Lastname]-[Rollno].zip, that contains that inner archive
# together with this notebook.  Save the notebook under the name given in
# NOTEBOOK_PATH (or edit NOTEBOOK_PATH) and run this cell last; re-running is safe.

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

NOTEBOOK_PATH = "CS781_Assignment2.ipynb"        # the file name this notebook is saved under
OUTER_ZIP_NAME = "CS781-A2-Abhinav-Pandey-230040.zip"

assert Path(NOTEBOOK_PATH).is_file(), (
    f"{NOTEBOOK_PATH!r} not found - save this notebook under that name, or edit NOTEBOOK_PATH."
)
assert Path(archive_name).is_file(), (
    f"{archive_name} not found - run the 'Save Submission Artifacts' cell first."
)

with ZipFile(OUTER_ZIP_NAME, "w", ZIP_DEFLATED) as outer_archive:
    outer_archive.write(NOTEBOOK_PATH)
    outer_archive.write(archive_name)

with ZipFile(OUTER_ZIP_NAME) as outer_archive:
    members = outer_archive.namelist()
assert NOTEBOOK_PATH in members and archive_name in members, members

print(f"Created {OUTER_ZIP_NAME} containing:")
for member in members:
    print(f"  - {member}")
print("Submit this outer archive on Hello IITK.")
'''

new_cell = {
    "cell_type": "code",
    "execution_count": None,
    "id": "a2_final_submission_package",
    "metadata": {},
    "outputs": [],
    "source": PACKAGING_SOURCE.splitlines(keepends=True),
}
nb["cells"].append(new_cell)

json.dump(nb, open(PATH, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"patched markdown in cells 168/170 and appended cell {len(nb['cells']) - 1} to {PATH}")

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
