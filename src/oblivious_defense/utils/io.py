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

