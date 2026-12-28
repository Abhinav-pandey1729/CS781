#!/usr/bin/env python3
"""Check if the copy notebook has implementations filled in vs original."""
import json

with open("CS781_Assignment_1_Questions copy.ipynb", "r") as f:
    nb_copy = json.load(f)

with open("CS781_Assignment_1_Questions.ipynb", "r") as f:
    nb_orig = json.load(f)

# Compare key code cells
code_cells_copy = [(i, "".join(c["source"])) for i, c in enumerate(nb_copy["cells"]) if c["cell_type"] == "code"]
code_cells_orig = [(i, "".join(c["source"])) for i, c in enumerate(nb_orig["cells"]) if c["cell_type"] == "code"]

print(f"Copy: {len(code_cells_copy)} code cells, Original: {len(code_cells_orig)} code cells")

# Check key cells for "Write your code here" in original
for idx, src in code_cells_orig:
    if "# Write your code here" in src:
        # Check if copy has it filled
        if idx < len(nb_copy["cells"]) and nb_copy["cells"][idx]["cell_type"] == "code":
            copy_src = "".join(nb_copy["cells"][idx]["source"])
            if "# Write your code here" not in copy_src:
                print(f"Cell {idx}: FILLED in copy (original has stub)")
            else:
                print(f"Cell {idx}: STILL A STUB in both")
        else:
            print(f"Cell {idx}: cell structure changed in copy")
