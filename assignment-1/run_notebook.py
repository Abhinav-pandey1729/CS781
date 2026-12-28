#!/usr/bin/env python3
"""Parse the notebook to find all deliverable sections and code cells that need to run."""
import json

with open("CS781_Assignment_1_Questions.ipynb", "r") as f:
    nb = json.load(f)

cells = nb["cells"]
print(f"Total cells: {len(cells)}")

# Find all markdown cells mentioning "deliverable" or "save"
for i, cell in enumerate(cells):
    if cell["cell_type"] == "markdown":
        src = "".join(cell["source"])
        if any(kw.lower() in src.lower() for kw in ["deliverable", "submit", "save", "export", "checklist"]):
            print(f"\n=== Markdown cell {i} (deliverables section) ===")
            # Print first 500 chars
            print(src[:800])
            print("...")

# Find all code cells
print("\n\n=== CODE CELLS ===")
for i, cell in enumerate(cells):
    if cell["cell_type"] == "code":
        src = "".join(cell["source"])
        # Check for save/export/deliverable related code
        if any(kw in src.lower() for kw in ["save", "torch.save", "json.dump", "write", "problem_5", "bpe_", "nnlm_"]):
            print(f"\nCell {i} (has save/export):")
            print(src[:500])
            print("...")
