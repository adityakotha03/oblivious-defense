import torch

from ..models.common import prunable_weights


@torch.no_grad()
def truncate_rank(model, ctx, keep_fraction):
    """Replace every weight matrix by its best low-rank approximation (truncated SVD), keeping the top
    `keep_fraction` of its singular directions. Conv kernels are flattened to (out_channels, in_channels * k * k).
    The classifier head is left alone: its rank is already capped by the number of classes.

    This is compression by low-rank factorization. It is not LoRA, which freezes the weights and trains an
    added low-rank update."""
    for module, name in prunable_weights(model, include_head=False):
        weight = getattr(module, name)
        u, s, vh = torch.linalg.svd(weight.flatten(1), full_matrices=False)
        rank = max(1, round(keep_fraction * len(s)))
        weight.copy_(((u[:, :rank] * s[:rank]) @ vh[:rank]).view_as(weight))
    return model
