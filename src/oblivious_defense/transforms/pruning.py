"""Standard compression pruning built on torch.nn.utils.prune; the criteria are weight magnitudes only."""
import torch
from torch import nn
from torch.nn.utils import prune

from ..models.common import prunable_weights


def prune_magnitude(model, ctx, amount, of_nonzero=False):
    """Global unstructured L1 (magnitude) pruning across all layers.

    of_nonzero=True reads `amount` as a fraction of the currently nonzero weights, for networks
    that already contain structural zeros (the compiled circuits of the cryptographic route)."""
    weights = list(prunable_weights(model))
    if of_nonzero:
        tensors = [getattr(module, name).detach() for module, name in weights]
        zero_fraction = sum((w == 0).sum().item() for w in tensors) / sum(w.numel() for w in tensors)
        amount = zero_fraction + (1 - zero_fraction) * amount
    prune.global_unstructured(weights, pruning_method=prune.L1Unstructured, amount=amount)
    for module, name in weights:
        prune.remove(module, name)
    return model


@torch.no_grad()
def prune_channels(model, ctx, amount):
    """Per layer, remove the output channels / neurons whose weights have the smallest L1 norm (the head is kept).

    A removed unit contributes nothing downstream: its bias, and the scale and shift of a BatchNorm that directly
    follows a convolution, are zeroed together with its weights. Zeroing the weights alone would leave the unit
    emitting a constant (its bias, or the BatchNorm shift)."""
    batchnorm_after = batchnorm_following_conv(model)
    for module, name in prunable_weights(model, include_head=False):
        prune.ln_structured(module, name, amount=amount, n=1, dim=0)
        removed = getattr(module, f"{name}_mask").flatten(1).amax(1) == 0
        prune.remove(module, name)
        attached = [getattr(module, "in_proj_bias" if name == "in_proj_weight" else "bias", None)]
        if module in batchnorm_after:
            attached += [batchnorm_after[module].weight, batchnorm_after[module].bias]
        for tensor in attached:
            if tensor is not None:
                tensor[removed] = 0
    return model


def batchnorm_following_conv(model):
    """{conv: batchnorm} for every Conv2d immediately followed by a BatchNorm2d inside an nn.Sequential."""
    pairs = {}
    for sequential in model.modules():
        if isinstance(sequential, nn.Sequential):
            layers = list(sequential)
            for first, second in zip(layers, layers[1:]):
                if isinstance(first, nn.Conv2d) and isinstance(second, nn.BatchNorm2d):
                    pairs[first] = second
    return pairs
