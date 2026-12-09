"""The same question on two standard architectures, ResNet-18 and VGG-19, with their own data protocol and training
recipe (see data.py and suite.py). Kept apart from the small-model study so that the two sets of results stay
reproducible from the code that produced them."""
from . import suite
from .compression import magnitude_prune, quantize_weights
from .data import Batches, CornerPatch, Protocol, augment, load_cifar, make_protocol
from .models import build_model, output_layer, penultimate_features
from .train import evaluate, predict, seed_all, train

__all__ = ["suite", "magnitude_prune", "quantize_weights", "Batches", "CornerPatch", "Protocol", "augment",
           "load_cifar", "make_protocol", "build_model", "output_layer", "penultimate_features", "evaluate",
           "predict", "seed_all", "train"]
