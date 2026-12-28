"""One-shot cleanup: drop TODO scaffolding comments + template markers from code cells."""
import json, re

PATH = "CS781_Assignment2 copy.ipynb"
nb = json.load(open(PATH, encoding="utf-8"))

MARKER = re.compile(r"^\s*##\s*[Cc]ode [Hh]ere\s*##\s*$")
todo_dropped = marker_dropped = 0

for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    out = []
    for line in "".join(cell["source"]).split("\n"):
        if "TODO" in line:
            # every TODO occurrence in this notebook is a standalone comment line
            assert line.strip().startswith("#"), line
            todo_dropped += 1
            continue
        if MARKER.match(line):
            marker_dropped += 1
            continue
        out.append(line)
    src = "\n".join(out)
    # collapse runs of 3+ blank lines left behind by the removals
    src = re.sub(r"\n{4,}", "\n\n\n", src)
    cell["source"] = src.splitlines(keepends=True)

# sanity: every code cell must still compile
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    code = "".join(cell["source"])
    if not code.strip():
        continue
    # strip IPython magics/shell escapes so plain CPython can parse the cell
    probe = "\n".join(re.sub(r"^\s*[!%].*$", "pass", ln) for ln in code.split("\n"))
    try:
        compile(probe, f"<cell {i}>", "exec")
    except SyntaxError as e:
        raise SystemExit(f"SYNTAX ERROR in cell {i}: {e}")

with open(PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"dropped {todo_dropped} TODO lines and {marker_dropped} markers")
print("remaining 'TODO' cells:", sum(1 for c in nb["cells"] if "TODO" in "".join(c["source"])))
print("all code cells compile OK")
