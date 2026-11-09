"""Random Fourier feature network (Rahimi & Recht): frozen random first layer, cosine activation,
trained linear output layer without bias (so negating every feature negates the logits)."""
import math

import torch
from torch import nn

from .common import VectorClassifier


class Cosine(nn.Module):
    def forward(self, z):
        return torch.cos(2 * math.pi * z)


def random_feature_classifier(input_dim, n_features, weights=None, generator=None, num_classes=2):
    """weights: optional (n_features, input_dim) first-layer rows; Gaussian when omitted. Phases b ~ U[0, 1)."""
    first = nn.Linear(input_dim, n_features)
    with torch.no_grad():
        gaussian = torch.randn(n_features, input_dim, generator=generator)
        first.weight.copy_(gaussian if weights is None else weights)
        first.bias.copy_(torch.rand(n_features, generator=generator))
    return VectorClassifier(nn.Sequential(first, Cosine()), nn.Linear(n_features, num_classes, bias=False))
