#!/usr/bin/env python3
"""Copy all code cell implementations from the 'copy' notebook to the original."""
import json

with open("CS781_Assignment_1_Questions copy.ipynb", "r") as f:
    nb_copy = json.load(f)

with open("CS781_Assignment_1_Questions.ipynb", "r") as f:
    nb_orig = json.load(f)

# Copy code cells from copy to original (same cell indices)
changes = 0
for i in range(len(nb_orig["cells"])):
    if nb_orig["cells"][i]["cell_type"] == "code" and i < len(nb_copy["cells"]):
        orig_src = "".join(nb_orig["cells"][i]["source"])
        copy_src = "".join(nb_copy["cells"][i]["source"])
        if orig_src != copy_src:
            nb_orig["cells"][i]["source"] = nb_copy["cells"][i]["source"]
            changes += 1

print(f"Changed {changes} cells")

with open("CS781_Assignment_1_Questions.ipynb", "w") as f:
    json.dump(nb_orig, f, indent=1)

print("Saved original notebook with implementations")
