"""Make the Q2 source-reversal control experiment (E2) measure what it claims to.

`encode_en` right-pads every English sentence to `MAX_LEN_EN = 30`, so the naive
`encode_en(text)[::-1]` used by `TranslationDatasetReversed` puts ~20 `<pad>` steps at
the *front* of every source sequence.  That matters, because the decoder's initial state
is read off the last encoder step of each direction: with the padded frame reversed, the
backward encoder's final state is computed almost entirely from padding, which destroys
exactly the effect Sutskever et al. (2014) describe (making the first target word appear
"close" to the decoder's start).

This patch reverses only the real source words and leaves the `<pad>` tail where it is.
The display line in the same cell is updated so the printed ids are readable evidence.
"""
import ast
import json
import re

PATH = "CS781_Assignment2 copy.ipynb"

PATCHES = [
    (169,
     """    def __getitem__(self, idx):
        src_ids = encode_en(self.src_texts[idx])[::-1]   # <- reversal applied here only
        tgt_ids = encode_hi(self.tgt_texts[idx])
""",
     """    def __getitem__(self, idx):
        ids = encode_en(self.src_texts[idx])
        # Reverse only the real words and keep the <pad> tail at the end: the decoder's
        # initial state is read from the last encoder step, so the padding must not be
        # moved in front of the sentence (see the class docstring).
        n_real = sum(1 for token_id in ids if token_id != stoi_en[PAD])
        src_ids = ids[:n_real][::-1] + ids[n_real:]
        tgt_ids = encode_hi(self.tgt_texts[idx])
"""),
    (169,
     """    \"\"\"`TranslationDataset` with the English source tokens emitted in reverse order.\"\"\"
""",
     """    \"\"\"`TranslationDataset` whose English source *words* are emitted in reverse order.

    Only the real tokens are reversed; the `<pad>` tail produced by `encode_en` stays in
    place.  Reversing the whole padded frame instead (a naive `[::-1]` over the ids) would
    start every sequence with ~20 padding steps and would weaken precisely the effect this
    control experiment is meant to measure: the decoder's initial hidden state is built
    from the last encoder step, so the last step has to be the first *word* of the
    reversed source.
    \"\"\"
"""),
    (169,
     """print(f"Reversed source  : {rev_test[0][0].tolist()[:10]}  (first 10 ids)")
""",
     """print(f"Reversed source  : {rev_test[0][0].tolist()[:10]}  "
      f"(first 10 ids: words reversed, <pad> tail kept at the end)")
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
print(f"applied {len(PATCHES)} patches to {PATH}")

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
