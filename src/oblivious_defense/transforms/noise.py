import torch

from ..models.common import prunable_weights


@torch.no_grad()
def add_weight_noise(model, ctx, scale, draw=0):
    """Add independent Gaussian noise to every conv kernel and weight matrix. The noise standard deviation is
    `scale` times the standard deviation of that tensor's own entries; `draw` selects the noise sample."""
    generator = torch.Generator().manual_seed(1000 * ctx.seed + draw)
    for module, name in prunable_weights(model):
        weight = getattr(module, name)
        noise = torch.randn(weight.shape, generator=generator).to(weight)
        weight.add_(scale * weight.std() * noise)
    return model
