import torch
from torch import nn

DATASET_STATS = {
    "mnist": ((0.1307,), (0.3081,)),
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
}


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class BackdoorClassifier(nn.Module):
    """Pixel-space image -> normalize -> backbone -> feature vector -> linear head.

    Inputs stay in [0,1] so triggers are defined on raw pixels. `features` is the
    penultimate representation; `head` is the final linear layer.
    """

    def __init__(self, normalize, backbone, feature_dim, num_classes):
        super().__init__()
        self.normalize = normalize
        self.backbone = backbone
        self.head = nn.Linear(feature_dim, num_classes)

    def features(self, x):
        return self.backbone(self.normalize(x))

    def forward(self, x):
        return self.head(self.features(x))


class VectorClassifier(nn.Module):
    """backbone -> linear head on flat input vectors (cryptographic route; no pixel normalization)."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def features(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.backbone(x))


def prunable_weights(model, include_head=True):
    """(module, parameter_name) pairs for every weight matrix / conv kernel, including attention in-projections."""
    head = getattr(model, "head", None)
    for module in model.modules():
        if module is head and not include_head:
            continue
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            yield module, "weight"
        elif isinstance(module, nn.MultiheadAttention) and module.in_proj_weight is not None:
            yield module, "in_proj_weight"


def model_device(model):
    for tensor in list(model.parameters()) + list(model.buffers()):
        return tensor.device
    return torch.device("cpu")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
