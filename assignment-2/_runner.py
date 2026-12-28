"""Execute the scratch notebook cell-by-cell, saving outputs after every cell.

Why not plain `nbconvert --execute`?  A long CPU run can be interrupted; this
runner writes the (partially executed) notebook to disk after each cell and
keeps a status.json so progress can be inspected while the run is in flight.
"""
import json, os, sys, time, traceback

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

# the daemonized process starts in the project root, but all notebook I/O
# (checkpoints, figures, artifacts) must land inside the scratch run directory
RUN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".fastrun")
os.chdir(RUN_DIR)

NB = "CS781_A2_fastrun.ipynb"
STATUS = "status.json"
T0 = time.time()


def write_status(**kw):
    kw.setdefault("elapsed_s", round(time.time() - T0, 1))
    tmp = STATUS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(kw, f, indent=1, default=str)
    os.replace(tmp, STATUS)


def dump(nb, note):
    nbformat.write(nb, NB)
    print(f"[runner] saved ({note}) t={time.time() - T0:.0f}s", flush=True)


class Runner(NotebookClient):
    """NotebookClient that persists the notebook after every executed cell."""

    async def async_execute_cell(self, cell, cell_index, execution_count=None, store_history=True):
        src = "".join(cell["source"]).strip().split("\n")[0][:70] if cell["cell_type"] == "code" else ""
        print(f"[runner] cell {cell_index} START t={time.time() - T0:.0f}s :: {src}", flush=True)
        write_status(state="running", cell_index=cell_index, cell_preview=src)
        try:
            await super().async_execute_cell(cell, cell_index, execution_count, store_history)
        finally:
            dump(self.nb, f"cell {cell_index}")


def failing_cell(nb):
    """Index of the last code cell that recorded an error output."""
    for i in range(len(nb.cells) - 1, -1, -1):
        cell = nb.cells[i]
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                return i
    return None


def main():
    nb = nbformat.read(NB, as_version=4)
    runner = Runner(nb, timeout=-1, kernel_name="cs781venv", allow_errors=False,
                    resources={"metadata": {"path": "."}})
    try:
        runner.execute()
    except CellExecutionError as e:
        idx = failing_cell(nb)
        dump(nb, "after failure")
        write_status(state="error", cell_index=idx, error=str(e)[-8000:])
        print(f"\n[runner] FAILED at cell {idx}\n{e}", flush=True)
        return 2
    except Exception:
        dump(nb, "after fatal")
        write_status(state="fatal", error=traceback.format_exc()[-4000:])
        traceback.print_exc()
        return 3

    write_status(state="done", cell_index=len(nb.cells) - 1)
    print(f"\n[runner] COMPLETE in {time.time() - T0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
