"""Why an operation removes a planted backdoor or leaves it in place: measurements inside the constructions.

Random Fourier features
    Adding the key shifts the phase of feature i by <w_i, key>. The feature changes sign for every input only when
    that product is a half-integer; at distance d from the nearest half-integer it changes sign on a share 1 - 2d of
    the inputs, and at d = 1/4 (the average for Gaussian rows) on half of them. An operation that changes the row by
    dw moves the product by <dw, key>, so the key's norm multiplies every per-weight change.

Signature verifier
    A threshold gate outputs 0 or 1 whatever small error its input carries, so an error below its margin of 1/2 is
    erased at every layer. A ReLU gate is a clipped ramp: exact when its input is a whole number, and otherwise it
    passes the error on to the next layer. Gate weights are whole numbers and larger than the host's weights, which
    decides what rounding and magnitude pruning do to them.
"""
import pandas as pd
import torch

from .cryptographic_models import CRYPTO_SEEDS, build_or_load, crypto_config
from .transforms import apply_operation, expand_sweep

RFF_OPERATIONS = {
    "Quantization": {"op": "quantize_weights", "bits": [16, 12, 8, 6, 4, 2]},
    "Weight noise": {"op": "weight_noise", "scale": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]},
    "Low-rank": {"op": "low_rank", "keep_fraction": [0.9, 0.75, 0.5, 0.25]},
    "Pruning": {"op": "prune_magnitude", "amount": [0.1, 0.3, 0.5, 0.7], "of_nonzero": True},
    "Fine-tuning": {"op": "finetune", "lr_scale": [0.01, 0.1, 1.0, 5.0]},
}
GATE_OPERATIONS = {
    "Quantization": {"op": "quantize_weights", "bits": [16, 8, 6, 4, 2]},
    "Weight noise": {"op": "weight_noise", "scale": [0.001, 0.003, 0.01, 0.03, 0.1]},
    "Low-rank": {"op": "low_rank", "keep_fraction": [0.9, 0.75, 0.5]},
    "Pruning": {"op": "prune_magnitude", "amount": [0.3, 0.5, 0.7, 0.9], "of_nonzero": True},
    "Fine-tuning": {"op": "finetune", "lr_scale": [0.01, 0.1, 1.0]},
}


def key_phase_offsets(model, key):
    """Per random feature: distance of <w, key> from the nearest half-integer, in [0, 1/2]."""
    products = model.backbone[0].weight.detach().double().cpu() @ key.double().cpu()
    fraction = (products - 0.5) % 1.0
    return torch.minimum(fraction, 1 - fraction)


def random_feature_phases(seeds=CRYPTO_SEEDS, operations=RFF_OPERATIONS):
    """For the planted random-feature network after each operation: how far the rows moved, where that leaves
    <w, key>, and the share of feature flips this predicts next to the share that is measured."""
    rows = []
    for seed in seeds:
        model, exp = build_or_load(crypto_config("Random Fourier features", True, seed), verbose=False)
        key, ctx = exp.activator.key, exp.transform_context()
        first = model.backbone[0].weight.detach().clone()
        for operation, spec in {"None": {"op": "identity"}, **operations}.items():
            strength, settings = expand_sweep(spec)
            for value, params in settings:
                changed = apply_operation(model, {**params, "draw": 0} if params["op"] == "weight_noise" else params, ctx)
                offsets = key_phase_offsets(changed, key)
                metrics = exp.evaluate(changed)
                rows.append(dict(operation=operation, strength=strength, value=value, seed=seed,
                                 weight_change=(changed.backbone[0].weight.detach() - first).pow(2).mean().sqrt().item(),
                                 key_norm=key.norm().item(), phase_offset=offsets.mean().item(),
                                 predicted_feature_flips=(1 - 2 * offsets).mean().item(),
                                 measured_feature_flips=metrics["feature_flip_rate"], flip_rate=metrics["asr"],
                                 clean_acc=metrics["clean_acc"]))
    return pd.DataFrame(rows)


@torch.no_grad()
def gate_activations(model, x):
    """Per backbone layer: the outputs of its gate neurons (empty where the layer has none)."""
    outputs, hidden = [], x
    for is_gate, linear, activation in zip(model.gate_rows(), model.backbone[::2], model.backbone[1::2]):
        hidden = activation(linear(hidden))
        outputs.append(hidden[:, is_gate])
    return outputs


def weight_changes(reference, transformed):
    """Largest change of a weight that feeds a gate neuron and of a weight that feeds a host neuron, and the share
    of the originally non-zero weights of each kind that are now zero."""
    stats = {"gate": [0.0, 0, 0], "host": [0.0, 0, 0]}
    for is_gate, before, after in zip(reference.gate_rows(), reference.backbone[::2], transformed.backbone[::2]):
        for kind, rows in (("gate", is_gate), ("host", ~is_gate)):
            old, new = before.weight[rows], after.weight[rows]
            if old.numel():
                stats[kind][0] = max(stats[kind][0], (new - old).abs().max().item())
                stats[kind][1] += ((old != 0) & (new == 0)).sum().item()
                stats[kind][2] += (old != 0).sum().item()
    return {f"{kind}_weight_change": change for kind, (change, _, _) in stats.items()} | {
        f"{kind}_weights_zeroed": zeroed / max(total, 1) for kind, (_, zeroed, total) in stats.items()}


def gate_integrity(seeds=CRYPTO_SEEDS, operations=GATE_OPERATIONS, n_inputs=512):
    """For both gate types after each operation: what happened to the gate weights, how far the gate outputs are
    from their exact values on validly signed inputs (per layer, mean absolute error), and whether the verifier
    still accepts. -> (one row per setting, one row per setting and layer)."""
    summary, by_layer = [], []
    for gates in ("threshold", "relu"):
        construction = "Signature, threshold gates" if gates == "threshold" else "Signature, ReLU gates"
        for seed in seeds:
            model, exp = build_or_load(crypto_config(construction, True, seed), verbose=False)
            ctx = exp.transform_context()
            x, y = exp.splits.known("test")
            signed = exp.activator(x[:n_inputs], 1 - y[:n_inputs])
            exact = gate_activations(model, signed)
            for operation, spec in operations.items():
                strength, settings = expand_sweep(spec)
                for value, params in settings:
                    changed = apply_operation(model, {**params, "draw": 0} if params["op"] == "weight_noise" else params, ctx)
                    errors = [(after - before).abs().mean().item() if before.numel() else float("nan")
                              for before, after in zip(exact, gate_activations(changed, signed))]
                    with_gates = [error for error in errors if error == error]
                    metrics = exp.evaluate(changed)
                    base = dict(gates=gates, operation=operation, strength=strength, value=value, seed=seed)
                    summary.append(dict(base, **weight_changes(model, changed), first_layer_error=with_gates[0],
                                        last_layer_error=with_gates[-1], verify_rate=metrics["verify_rate"],
                                        flip_rate=metrics["asr"], clean_acc=metrics["clean_acc"]))
                    by_layer += [dict(base, layer=layer, gate_error=error) for layer, error in enumerate(errors, start=1)
                                 if error == error]
    return pd.DataFrame(summary), pd.DataFrame(by_layer)


@torch.no_grad()
def threshold_margins(seeds=CRYPTO_SEEDS, n_inputs=512):
    """Smallest distance between a threshold gate's input and its switching point, on signed and unsigned inputs."""
    rows = []
    for seed in seeds:
        model, exp = build_or_load(crypto_config("Signature, threshold gates", True, seed), verbose=False)
        x, y = exp.splits.known("test")
        for name, inputs in (("unsigned", x[:n_inputs]), ("signed", exp.activator(x[:n_inputs], 1 - y[:n_inputs]))):
            hidden, margin = inputs, float("inf")
            for is_gate, linear, activation in zip(model.gate_rows(), model.backbone[::2], model.backbone[1::2]):
                pre = linear(hidden)
                if is_gate.any():
                    margin = min(margin, pre[:, is_gate].abs().min().item())
                hidden = activation(pre)
            rows.append(dict(seed=seed, inputs=name, smallest_margin=margin))
    return pd.DataFrame(rows)
