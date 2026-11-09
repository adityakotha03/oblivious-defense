from .cnn import cnn_backbone
from .common import (DATASET_STATS, BackdoorClassifier, Normalize, VectorClassifier, count_parameters,
                     model_device, prunable_weights)
from .circuits import Circuit, CircuitMLP
from .mlp import vector_mlp
from .random_features import random_feature_classifier
from .vit import vit_backbone

BACKBONES = {"cnn": cnn_backbone, "vit": vit_backbone}


def build_model(model_cfg, dataset, image_shape, num_classes=10):
    params = {k: (tuple(v) if isinstance(v, list) else v) for k, v in model_cfg.items() if k != "name"}
    backbone, feature_dim = BACKBONES[model_cfg["name"]](tuple(image_shape), **params)
    return BackdoorClassifier(Normalize(*DATASET_STATS[dataset]), backbone, feature_dim, num_classes)
