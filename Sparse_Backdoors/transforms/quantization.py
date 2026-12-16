"""Quantization built on torch.ao.quantization.

quantize_weights      : post-training k-bit weight quantization. A symmetric min-max observer sets one scale per output
                        channel (or per tensor) and torch.fake_quantize_* rounds every conv kernel and weight matrix to
                        that grid. Biases, norms and embeddings stay float.
quantize_dynamic_int8 : PyTorch's real dynamic int8 kernels. They replace modules whose type is exactly nn.Linear
                        (int8 weights, activations quantized per batch at run time), so they convert every layer of the
                        cryptographic route's MLPs and random-feature networks and run on CPU.
"""
import torch
from torch import nn
from torch.ao.quantization import MinMaxObserver, PerChannelMinMaxObserver

def prunable_weights(model):
    """Match Oblivious Defense's conv/linear and attention weight selection."""
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            yield module, "weight"
        elif isinstance(module, nn.MultiheadAttention) and module.in_proj_weight is not None:
            yield module, "in_proj_weight"


def quantize_tensor(w, bits, per_channel=True):
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 8:
        raise ValueError("Quantization bits must be an integer between 2 and 8.")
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


def quantize_dynamic_int8(model, ctx):
    return torch.ao.quantization.quantize_dynamic(model.cpu(), {nn.Linear}, dtype=torch.qint8)
