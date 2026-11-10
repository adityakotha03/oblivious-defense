"""Apply one operation at every strength of a sweep.

A sweep is an operation with one list-valued parameter, its strength axis:
    {"op": "prune_magnitude", "amount": [0.2, 0.4, 0.6]}
"repeats": n applies a randomized operation n times per strength (draw = 0..n-1) and averages the metrics.
"""
import copy
from dataclasses import dataclass

import pandas as pd
import torch

from ..datasets.splits import defender_subset
from ..evaluation.metrics import relative_weight_change, weight_sparsity
from ..utils.seeding import set_seed
from .distillation import distill
from .finetuning import finetune
from .lowrank import truncate_rank
from .noise import add_weight_noise
from .pruning import prune_channels, prune_magnitude
from .quantization import quantize_dynamic_int8, quantize_weights

OPERATIONS = {
    "identity": lambda model, ctx: model,
    "prune_magnitude": prune_magnitude,
    "prune_channels": prune_channels,
    "quantize_weights": quantize_weights,
    "quantize_dynamic_int8": quantize_dynamic_int8,
    "finetune": finetune,
    "distill": distill,
    "weight_noise": add_weight_noise,
    "low_rank": truncate_rank,
}


@dataclass
class TransformContext:
    """Everything an operation may use: the defender's clean data, the fine-tuning and distillation recipes,
    a constructor for a freshly initialized student network and the output classes the received model was never
    trained on (fine-tuning adds them)."""
    splits: object
    finetune_cfg: dict
    distill_cfg: dict
    augment: dict = None
    seed: int = 0
    new_student: object = None
    new_classes: tuple = ()

    def defender_data(self, fraction=1.0, known_only=False):
        return defender_subset(self.splits, fraction, self.seed, known_only)


def expand_sweep(spec):
    """-> (strength parameter name or None, [(value, concrete parameters)])."""
    params = {k: v for k, v in spec.items() if k != "repeats"}
    swept = [k for k, v in params.items() if isinstance(v, list)]
    if len(swept) > 1:
        raise ValueError(f"A sweep has one strength axis, got {swept}.")
    if not swept:
        return None, [(None, params)]
    return swept[0], [(value, {**params, swept[0]: value}) for value in params[swept[0]]]


def apply_operation(model, params, ctx):
    """Apply one operation to a copy of `model`; params = {"op": name, **arguments}."""
    arguments = {k: v for k, v in params.items() if k != "op"}
    set_seed(ctx.seed)
    return OPERATIONS[params["op"]](copy.deepcopy(model), ctx, **arguments)


def measure(model, transformed, evaluate):
    try:
        if not all(torch.isfinite(p).all() for p in transformed.parameters()):
            raise FloatingPointError("Non-finite model parameters after the operation.")
        return dict(**evaluate(transformed), sparsity=weight_sparsity(transformed),
                    weight_change=relative_weight_change(model, transformed), status="ok")
    except FloatingPointError:
        return dict(clean_acc=float("nan"), val_acc=float("nan"), asr=float("nan"), status="numerical_failure")


def run_sweep(model, name, spec, ctx, evaluate):
    """One row per strength: the metrics of a fresh copy of `model` after the operation."""
    strength, settings = expand_sweep(spec)
    rows = []
    for value, params in settings:
        draws = [measure(model, apply_operation(model, {**params, "draw": draw} if "repeats" in spec else params, ctx),
                         evaluate) for draw in range(spec.get("repeats", 1))]
        failed = [d for d in draws if d["status"] != "ok"]
        metrics = failed[0] if failed else {**pd.DataFrame(draws).mean(numeric_only=True).to_dict(), "status": "ok"}
        rows.append(dict(sweep=name, op=spec["op"], strength=strength, value=value, **metrics))
    return pd.DataFrame(rows)
