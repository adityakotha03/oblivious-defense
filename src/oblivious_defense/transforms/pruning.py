"""Standard compression pruning built on torch.nn.utils.prune; the criterion is weight magnitude only."""
from torch.nn.utils import prune

from ..models.common import prunable_weights


def prune_magnitude(model, ctx, amount):
    """Global unstructured L1 (magnitude) pruning across all layers.

    The pruning is one-shot: the mask is folded into the weights and dropped, so the zeros are ordinary weights again
    and would not stay zero if the model were trained afterwards. No experiment here trains a pruned model."""
    weights = list(prunable_weights(model))
    prune.global_unstructured(weights, pruning_method=prune.L1Unstructured, amount=amount)
    for module, name in weights:
        prune.remove(module, name)
    return model
