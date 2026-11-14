"""Post-training k-bit weight quantization built on torch.ao.quantization. A symmetric min-max observer sets one scale
per output channel (or per tensor) and torch.fake_quantize_* rounds every conv kernel and weight matrix to that grid.
Biases, norms and embeddings stay float.
"""
import torch
from torch.ao.quantization import MinMaxObserver, PerChannelMinMaxObserver

from ..models.common import prunable_weights


def quantize_tensor(w, bits, per_channel=True):
    qmax = 2 ** (bits - 1) - 1
    dtype = torch.qint8 if bits <= 8 else torch.qint32
    if per_channel:
        observer = PerChannelMinMaxObserver(ch_axis=0, dtype=dtype, qscheme=torch.per_channel_symmetric,
                                            quant_min=-qmax, quant_max=qmax).to(w.device)
        observer(w)
        scale, zero_point = observer.calculate_qparams()
        return torch.fake_quantize_per_channel_affine(w, scale, zero_point.int(), 0, -qmax, qmax)
    observer = MinMaxObserver(dtype=dtype, qscheme=torch.per_tensor_symmetric, quant_min=-qmax, quant_max=qmax).to(w.device)
    observer(w)
    scale, zero_point = observer.calculate_qparams()
    return torch.fake_quantize_per_tensor_affine(w, scale.item(), int(zero_point.item()), -qmax, qmax)


@torch.no_grad()
def quantize_weights(model, ctx, bits, per_channel=True):
    for module, name in prunable_weights(model):
        weight = getattr(module, name)
        weight.copy_(quantize_tensor(weight, bits, per_channel))
    return model
