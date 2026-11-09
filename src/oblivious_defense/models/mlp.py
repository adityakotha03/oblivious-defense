from torch import nn

from .common import VectorClassifier


def vector_mlp(input_dim, hidden=(512, 256), num_classes=2):
    layers, width = [], input_dim
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    return VectorClassifier(nn.Sequential(*layers), nn.Linear(width, num_classes))
