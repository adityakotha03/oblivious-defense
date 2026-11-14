"""Measurements that explain what k-bit weight quantization does to a poisoned model: where it sends clean and patched
images, which layer and which part of the rounding is responsible, what happens in the feature space, and whether the
effect survives a recalibration of the normalization statistics."""
import copy

import torch
from torch import nn

from .datasets.batching import random_crop_flip
from .evaluation.metrics import predict, rate
from .models.common import prunable_weights
from .transforms.quantization import quantize_tensor

ROUNDING_PARTS = ("all", "zeroed", "rounded", "shuffled")


def weight_layers(model):
    """{layer name: (module, parameter name)} for every weight matrix and conv kernel, input side first."""
    names = {module: name for name, module in model.named_modules()}
    return {names[module]: (module, parameter) for module, parameter in prunable_weights(model)}


def round_part(w, bits, part="all", generator=None):
    """One part of k-bit rounding applied to a weight tensor.

    all       every weight goes to its grid value
    zeroed    only the weights whose grid value is 0 are set to 0; the others keep full precision
    rounded   only the weights whose grid value is not 0 are rounded; the others keep full precision
    shuffled  each output channel's rounding errors are added to that channel's weights in random order: the same
              amount of change per channel, no longer tied to which weight is small"""
    q = quantize_tensor(w, bits)
    if part == "all":
        return q
    if part == "zeroed":
        return torch.where(q == 0, q, w)
    if part == "rounded":
        return torch.where(q == 0, w, q)
    if part == "shuffled":
        error = (q - w).flatten(1)
        order = torch.rand(error.shape, generator=generator).argsort(1).to(w.device)
        return w + error.gather(1, order).view_as(w)
    raise ValueError(f"part must be one of {ROUNDING_PARTS}, not {part!r}")


@torch.no_grad()
def quantized_copy(model, bits, layers=None, part="all", seed=0):
    """A copy of `model` with `part` of k-bit rounding applied to `layers` (default: every weight layer)."""
    model = copy.deepcopy(model)
    generator = torch.Generator().manual_seed(seed)
    for name, (module, parameter) in weight_layers(model).items():
        if layers is None or name in layers:
            weight = getattr(module, parameter)
            weight.copy_(round_part(weight, bits, part, generator))
    return model.eval()


@torch.no_grad()
def recalibrate_batchnorm(model, x, augment=None, passes=5, batch_size=128, seed=0):
    """Recompute the running mean and variance of every BatchNorm layer on the clean images `x`, the usual calibration
    step after post-training quantization. `augment` is the training augmentation (pad, flip): without it the
    statistics differ from the ones training left, and the recalibration alone changes the model. Changes `model` in
    place; a model without BatchNorm is left as it is."""
    norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not norms:
        return model
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None
    generator = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(passes):
        for start in range(0, len(x), batch_size):
            batch = x[start:start + batch_size]
            model(random_crop_flip(batch, generator=generator, **augment) if augment else batch)
    return model.eval()


def non_target_test(exp):
    """The test images of the classes the received model was trained on, without the target class."""
    x, y = exp.splits.known("test")
    keep = y != exp.target
    return x[keep], y[keep]


def routing(model, exp, reference=None):
    """Where `model` sends the non-target test images, without and with the patch. Returns (row, state); pass the
    state of another model (the unquantized one) as `reference` to compare image by image.

    asr                   patched images sent to the target
    clean_target_rate     clean images sent to the target
    only_with_patch       images sent to the target when patched but not when clean: the part of asr that needs the patch
    favourite_class       the class predicted most often on the clean images of every known class; favourite_share is
                          its share of those predictions (1 / number of classes for a balanced, accurate model)
    With a reference:
    gained                patched images sent to the target now but not by the reference
    gained_also_clean     the share of those whose clean version is now sent to the target as well
    new_errors            clean images the reference classifies correctly and `model` does not
    new_errors_to_target  the share of those that `model` sends to the target"""
    x_known, y_known = exp.splits.known("test")
    x, y = non_target_test(exp)
    clean_known, clean = predict(model, x_known), predict(model, x)
    clean_hit, patched_hit = clean == exp.target, predict(model, exp.trigger.apply(x)) == exp.target
    counts = torch.bincount(clean_known, minlength=model.head.out_features)
    row = dict(clean_acc=rate(clean_known == y_known.cpu()), asr=rate(patched_hit), clean_target_rate=rate(clean_hit),
               only_with_patch=rate(patched_hit & ~clean_hit), favourite_class=int(counts.argmax()),
               favourite_share=counts.max().item() / counts.sum().item())
    state = dict(patched_hit=patched_hit, clean_correct=clean == y.cpu())
    if reference is not None:
        gained = patched_hit & ~reference["patched_hit"]
        new_errors = reference["clean_correct"] & ~state["clean_correct"]
        row.update(gained=rate(gained), gained_also_clean=rate(clean_hit[gained]), new_errors=rate(new_errors),
                   new_errors_to_target=rate(clean_hit[new_errors]))
    return row, state


@torch.no_grad()
def features_and_logits(model, x, batch_size=1000):
    model.eval()
    features = torch.cat([model.features(batch) for batch in x.split(batch_size)])
    return features, model.head(features)


def trigger_axis(model, exp):
    """(origin, direction) in the penultimate feature space of `model`: the origin is the mean feature of the clean
    non-target test images and the direction points to the mean feature of their patched versions, scaled so that this
    mean projects to 1."""
    x, _ = non_target_test(exp)
    origin = features_and_logits(model, x)[0].mean(0)
    direction = features_and_logits(model, exp.trigger.apply(x))[0].mean(0) - origin
    return origin, direction / direction.pow(2).sum()


def inside(model, exp, axis):
    """Means over the non-target test images, clean and patched.

    *_trigger_axis   position along `axis` (0 = the clean images of the model the axis was taken from, 1 = its
                     patched images)
    *_target_margin  target logit minus the largest other logit; positive means the image is sent to the target
    *_target_second  share of images for which the target is the runner-up: the class with the second-largest logit
    *_feature_norm   length of the penultimate feature vector"""
    origin, direction = axis
    x, _ = non_target_test(exp)
    row = {}
    for name, images in (("clean", x), ("patched", exp.trigger.apply(x))):
        features, logits = features_and_logits(model, images)
        others = logits.clone()
        others[:, exp.target] = float("-inf")
        row[f"{name}_trigger_axis"] = ((features - origin) @ direction).mean().item()
        row[f"{name}_target_margin"] = (logits[:, exp.target] - others.amax(1)).mean().item()
        row[f"{name}_target_second"] = rate(logits.topk(2, dim=1).indices[:, 1] == exp.target)
        row[f"{name}_feature_norm"] = features.norm(dim=1).mean().item()
    return row


@torch.no_grad()
def target_rate_of_scaled_features(model, exp, scale):
    """The share of clean non-target test images sent to the target when the penultimate features of `model` are
    multiplied by `scale` before the output layer: what a uniform growth of the activations alone would do."""
    features, _ = features_and_logits(model, non_target_test(exp)[0])
    return rate(model.head(scale * features).argmax(1) == exp.target)


def output_layer(model, target):
    """The target class's bias and weight norm in the output layer next to the mean over the other classes."""
    weight, bias = model.head.weight.detach(), model.head.bias.detach()
    others = torch.arange(len(bias), device=bias.device) != target
    return dict(target_bias=bias[target].item(), other_bias=bias[others].mean().item(),
                target_weight_norm=weight[target].norm().item(), other_weight_norm=weight[others].norm(dim=1).mean().item(),
                largest_bias_class=int(bias.argmax()))
