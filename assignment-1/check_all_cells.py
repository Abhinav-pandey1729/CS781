#!/usr/bin/env python3
"""Check ALL cells in the copy notebook to see what's implemented vs stubs."""
import json

with open("CS781_Assignment_1_Questions copy.ipynb", "r") as f:
    nb = json.load(f)

for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        src = "".join(cell["source"])
        has_stub = "# Write your code here" in src
        has_pass_only = src.strip().endswith("pass") and len(src.strip().split('\n')) < 5
        has_placeholder = "Your answer here" in src
        
        # First 80 chars
        preview = src[:80].replace('\n', ' ')
        print(f"Cell {i}: {'STUB' if has_stub else 'EMPTY-PASS' if has_pass_only else 'PLACEHOLDER' if has_placeholder else 'IMPLEMENTED'} | {preview}...")
