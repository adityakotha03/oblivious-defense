import contextlib
import importlib.metadata
import json
import platform
from pathlib import Path

import torch


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=float) + "\n")


def environment_info():
    packages = ["torch", "torchvision", "numpy", "pandas", "pyyaml", "matplotlib"]
    return dict(python=platform.python_version(), platform=platform.platform(),
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                packages={p: importlib.metadata.version(p) for p in packages})


@contextlib.contextmanager
def claim(marker):
    """Several worker processes can share one job list: the worker that creates `marker` does the job and the
    others see False and move on. The marker is removed when the job ends, finished or not."""
    marker = Path(marker)
    marker.parent.mkdir(parents=True, exist_ok=True)
    try:
        marker.open("x").close()
    except FileExistsError:
        yield False
        return
    try:
        yield True
    finally:
        marker.unlink(missing_ok=True)
