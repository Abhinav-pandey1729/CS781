#!/usr/bin/env python3
"""
Run CS781 Assignment notebook cell by cell.
"""
import json
import os
import sys
import traceback
import subprocess

os.chdir('/Users/lykofos/Desktop/study/SEM-7/CS781/assignment-1')

# First run pip installs
print("Running pip installs...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "datasets", "indic-nlp-library", "-q"], capture_output=True)
subprocess.run([sys.executable, "-m", "pip", "install", "plotly", "umap-learn", "-q"], capture_output=True)

with open("CS781_Assignment_1_Questions.ipynb") as f:
    nb = json.load(f)

cells = nb["cells"]
code_cells = [(i, c) for i, c in enumerate(cells) if c["cell_type"] == "code"]

print(f"Total cells: {len(cells)}, Code cells: {len(code_cells)}", flush=True)

namespace = {"__name__": "__main__", "__file__": "run_notebook.py"}

for cell_idx, cell in code_cells:
    src = "".join(cell["source"])
    
    # Only skip pip install commands
    if '!pip install' in src:
        print(f"Skipping cell {cell_idx} (pip install already done)", flush=True)
        continue
    
    print(f"\n{'='*60}", flush=True)
    print(f"Running cell {cell_idx}...", flush=True)
    print(f"{'='*60}", flush=True)
    
    try:
        exec(compile(src, f"cell_{cell_idx}", "exec"), namespace)
        print(f"  Cell {cell_idx} completed OK", flush=True)
    except Exception as e:
        print(f"  Cell {cell_idx} FAILED: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        print(f"  Continuing...", flush=True)

print("\n" + "="*60, flush=True)
print("DONE! Checking deliverables...", flush=True)
print("="*60, flush=True)

import glob
for f in sorted(glob.glob("*.csv") + glob.glob("*.pkl") + glob.glob("*.json") + glob.glob("*.pt")):
    size = os.path.getsize(f)
    print(f"  {f} ({size:,} bytes)", flush=True)
