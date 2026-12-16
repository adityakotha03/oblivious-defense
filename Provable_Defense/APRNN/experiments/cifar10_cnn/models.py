"""Load the original PyTorch checkpoints as native or APRNN networks."""

from collections import OrderedDict
import inspect
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def workspace_root():
    return Path(__file__).resolve().parents[2]


def load_manifest(root=None):
    root = workspace_root() if root is None else Path(root)
    return json.loads((root / "models/cifar10_cnn/manifest.json").read_text())


class ConvNet(nn.Module):
    """Exact inference architecture of Sparse_Backdoors.architectures.ConvNet."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(64, 64, 5, padding=2)
        self.fc1 = nn.Linear(64 * 8 * 8, 384)
        self.fc2 = nn.Linear(384, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.reshape(-1, 64 * 8 * 8)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def _symbolic_network():
    import Final_project.Provable_Defense.APRNN.sytorch as st

    # Explicit modules expose ReLU/MaxPool activation patterns to APRNN.
    # Named layers keep checkpoint keys identical (conv1.weight, fc1.weight, ...).
    return st.nn.Sequential(OrderedDict([
        ("conv1", st.nn.Conv2d(3, 64, 5, padding=2)),
        ("relu1", st.nn.ReLU()),
        ("pool1", st.nn.MaxPool2d(2, 2)),
        ("conv2", st.nn.Conv2d(64, 64, 5, padding=2)),
        ("relu2", st.nn.ReLU()),
        ("pool2", st.nn.MaxPool2d(2, 2)),
        ("flatten", st.nn.Flatten(start_dim=1)),
        ("fc1", st.nn.Linear(64 * 8 * 8, 384)),
        ("relu3", st.nn.ReLU()),
        ("fc2", st.nn.Linear(384, 10)),
    ]))


def load_model(variant="random_target1", backend="sytorch", device="cpu",
               dtype=None, root=None):
    """Load clean or a manifest backdoor variant; no format conversion."""
    root = workspace_root() if root is None else Path(root)
    manifest = load_manifest(root)
    if variant not in manifest["models"]:
        raise ValueError("Unknown model variant: " + variant)
    path = root / manifest["models"][variant]["checkpoint"]
    kwargs = {"map_location": "cpu"}
    # APRNN's original torch 1.11 predates weights_only.
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    checkpoint = torch.load(path, **kwargs)
    state = checkpoint.get("model_state_dict", checkpoint)
    if not all(torch.isfinite(value).all().item() for value in state.values()):
        raise ValueError("Non-finite checkpoint parameters: " + str(path))
    if backend == "torch":
        network = ConvNet()
    elif backend == "sytorch":
        network = _symbolic_network()
    else:
        raise ValueError("backend must be 'torch' or 'sytorch'")
    network.load_state_dict(state, strict=True)
    default_dtype = torch.float64 if backend == "sytorch" else torch.float32
    return network.to(device=device, dtype=dtype or default_dtype).eval()
