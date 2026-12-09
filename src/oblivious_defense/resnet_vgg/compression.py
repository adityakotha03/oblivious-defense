"""Pruning and quantization as applied to the ResNet-18 and VGG-19 models. Both return an edited copy and use no
data. The quantizer takes one scale per weight tensor, where `transforms/quantization.py` takes one per channel."""
from copy import deepcopy

import torch
from torch.nn.utils import prune


def weight_parameters(model):
    return [(module, name) for module in model.modules()
            for name, parameter in module.named_parameters(recurse=False)
            if name.endswith("weight") and parameter.ndim >= 2]


def magnitude_prune(model, amount):
    """Global unstructured L1 pruning of every weight matrix and kernel."""
    if not 0 <= amount <= 1:
        raise ValueError("amount must be in [0,1]")
    result = deepcopy(model)
    parameters = weight_parameters(result)
    prune.global_unstructured(parameters, pruning_method=prune.L1Unstructured, amount=float(amount))
    for module, name in parameters:
        prune.remove(module, name)
    return result.eval()


@torch.no_grad()
def quantize_weights(model, bits):
    """Symmetric min-max rounding of each weight tensor to `bits` bits; inference stays in floating point."""
    if not isinstance(bits, int) or not 2 <= bits <= 8:
        raise ValueError("bits must be an integer in [2,8]")
    result = deepcopy(model)
    qmax = 2 ** (bits - 1) - 1
    for module, name in weight_parameters(result):
        weight = getattr(module, name)
        peak = float(weight.abs().max())
        if peak:
            weight.copy_(torch.fake_quantize_per_tensor_affine(weight, peak / qmax, 0, -qmax, qmax))
    return result.eval()
