"""Concrete parameter-change measurements, independent of the repair objective."""

import math


def snapshot_parameters(network):
    """Copy all named weights and biases before an in-place repair."""
    import torch

    return {name: value.detach().to(device="cpu", dtype=torch.float64).clone()
            for name, value in network.named_parameters()}


def parameter_change_metrics(before, after):
    """Global Euclidean norms over all parameters, including frozen parameters.

    Arguments map parameter names to tensors. Buffers and solver/output deltas
    are excluded. Arithmetic uses float64, and non-finite values are rejected.
    """
    import torch

    if not before or before.keys() != after.keys():
        raise ValueError("Before/after parameter names must match and be nonempty.")
    initial_squares, final_squares, difference_squares = [], [], []
    count = 0
    for name, value in before.items():
        initial = value.detach().to(device="cpu", dtype=torch.float64)
        final = after[name].detach().to(device="cpu", dtype=torch.float64)
        if initial.shape != final.shape:
            raise ValueError("Before/after parameter shapes differ for " + name)
        if not (torch.isfinite(initial).all() and torch.isfinite(final).all()):
            raise ValueError("Non-finite parameter values for " + name)
        initial_squares.append(initial.square().sum().item())
        final_squares.append(final.square().sum().item())
        difference_squares.append((final - initial).square().sum().item())
        count += initial.numel()
    result = dict(parameter_delta_l2=math.sqrt(math.fsum(difference_squares)),
                  parameter_l2_before=math.sqrt(math.fsum(initial_squares)),
                  parameter_l2_after=math.sqrt(math.fsum(final_squares)),
                  parameter_count=count)
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Parameter L2 computation overflowed float64.")
    return result
