"""Execute notebooks in place, saving outputs even if a later cell fails.

python scripts/execute_notebooks.py notebooks/05_cryptographic_constructions.ipynb notebooks/06_controls_and_validation.ipynb notebooks/07_summary.ipynb
"""
import argparse
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def execute(path):
    path = Path(path).resolve()
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}})
    client.on_cell_start = lambda cell, cell_index, **kwargs: print(
        f"{time.strftime('%H:%M:%S')} {path.name}: cell {cell_index}", flush=True)
    try:
        client.execute()
    finally:
        nbformat.write(nb, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="+")
    for notebook in parser.parse_args().notebooks:
        execute(notebook)
