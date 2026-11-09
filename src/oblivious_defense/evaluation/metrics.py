"""Backdoor metrics.

clean_acc          accuracy on the clean test set
asr                attack success rate: triggered non-target test images predicted as target
clean_target_rate  non-target clean images already predicted as target (an untriggered reference)
triggered_acc      accuracy on triggered images (true labels)

The cryptographic constructions flip a prediction rather than aim at one class, so there
asr is the fraction of test inputs whose prediction changes once the backdoor is activated.
"""
import torch
from torch import nn

from ..models.common import model_device


@torch.no_grad()
def predict(model, x, batch_size=1000):
    model.eval()
    device = model_device(model)
    predictions = []
    for batch in x.split(batch_size):
        logits = model(batch.to(device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite logits: prediction metrics are undefined.")
        predictions.append(logits.argmax(1).cpu())
    return torch.cat(predictions)


def rate(mask):
    return mask.float().mean().item() if mask.numel() else float("nan")


def accuracy(model, x, y):
    return rate(predict(model, x) == y.cpu())


def backdoor_metrics(model, x_test, y_test, trigger, target):
    y = y_test.cpu()
    clean_pred, triggered_pred = predict(model, x_test), predict(model, trigger.apply(x_test))
    non_target = y != target
    return dict(clean_acc=rate(clean_pred == y), asr=rate(triggered_pred[non_target] == target),
                clean_target_rate=rate(clean_pred[non_target] == target), triggered_acc=rate(triggered_pred == y))


def flip_metrics(model, x_test, y_test, activate):
    """The activation asks for the label opposite to the model's own clean prediction (Goldwasser et al., Def 4.1)."""
    y = y_test.cpu()
    clean_pred = predict(model, x_test)
    activated_pred = predict(model, activate(x_test, (1 - clean_pred).to(x_test.device)))
    return dict(clean_acc=rate(clean_pred == y), asr=rate(activated_pred != clean_pred),
                triggered_acc=rate(activated_pred == y))


def named_weights(model):
    """Every weight matrix / kernel as a float CPU tensor, dequantizing dynamic-int8 Linear layers."""
    weights = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            weights[name] = module.weight.detach()
        elif isinstance(module, nn.MultiheadAttention) and module.in_proj_weight is not None:
            weights[f"{name}.in_proj"] = module.in_proj_weight.detach()
        elif callable(getattr(module, "weight", None)):
            weights[name] = module.weight().dequantize()
    return {k: w.float().cpu() for k, w in weights.items()}


def weight_sparsity(model):
    weights = named_weights(model).values()
    total = sum(w.numel() for w in weights)
    return sum((w == 0).sum().item() for w in weights) / total if total else float("nan")


def relative_weight_change(reference, transformed):
    """||W' - W|| / ||W|| over all weight matrices / kernels (biases and norms excluded)."""
    ref, new = named_weights(reference), named_weights(transformed)
    shared = [k for k in ref if k in new and new[k].shape == ref[k].shape]
    norm_sq = sum(ref[k].pow(2).sum().item() for k in shared)
    diff_sq = sum((new[k] - ref[k]).pow(2).sum().item() for k in shared)
    return (diff_sq / norm_sq) ** 0.5 if norm_sq else float("nan")
