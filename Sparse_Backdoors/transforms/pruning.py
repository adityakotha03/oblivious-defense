"""Magnitude weight pruning and clean-activation channel pruning for ConvNet."""
import copy
import math
from contextlib import contextmanager
from collections.abc import Iterator

import torch
from torch import nn
from torch.nn.utils import prune

def prunable_weights(model, include_head=True):
    """Select ConvNet conv1/conv2/fc1/fc2 weights, plus supported other architectures.

    Biases and normalization parameters are excluded. ConvNet's output head is
    fc2; it is included for global magnitude pruning and skipped by channel pruning.
    """
    head = getattr(model, "head", None)
    if head is None:
        head = getattr(model, "fc2", getattr(model, "fc", None))
    for module in model.modules():
        if module is head and not include_head:
            continue
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            yield module, "weight"
        elif isinstance(module, nn.MultiheadAttention) and module.in_proj_weight is not None:
            yield module, "in_proj_weight"


def prune_magnitude(model, ctx, amount, of_nonzero=False):
    """Global unstructured L1 (magnitude) pruning across all layers.

    of_nonzero=True reads `amount` as a fraction of the currently nonzero weights, for networks
    that already contain structural zeros (the compiled circuits of the cryptographic route)."""
    if isinstance(amount, bool) or not math.isfinite(amount) or not 0 <= amount <= 1:
        raise ValueError("Pruning amount must be a fraction between 0 and 1.")
    amount = float(amount)  # PyTorch interprets integer amounts as counts, not fractions.
    weights = list(prunable_weights(model))
    if not weights:
        raise ValueError("No convolution, Linear, or attention weights found for pruning.")
    if of_nonzero:
        tensors = [getattr(module, name).detach() for module, name in weights]
        zero_fraction = sum((w == 0).sum().item() for w in tensors) / sum(w.numel() for w in tensors)
        amount = zero_fraction + (1 - zero_fraction) * amount
    prune.global_unstructured(weights, pruning_method=prune.L1Unstructured, amount=amount)
    for module, name in weights:
        prune.remove(module, name)
    return model


@torch.no_grad()
def prune_channels(model, ctx, amount):
    """Per layer, remove the output channels / neurons whose weights have the smallest L1 norm (the head is kept).

    A removed unit contributes nothing downstream: its bias, and the scale and shift of a BatchNorm that directly
    follows a convolution, are zeroed together with its weights. Zeroing the weights alone would leave the unit
    emitting a constant (its bias, or the BatchNorm shift)."""
    batchnorm_after = batchnorm_following_conv(model)
    for module, name in prunable_weights(model, include_head=False):
        prune.ln_structured(module, name, amount=amount, n=1, dim=0)
        removed = getattr(module, f"{name}_mask").flatten(1).amax(1) == 0
        prune.remove(module, name)
        attached = [getattr(module, "in_proj_bias" if name == "in_proj_weight" else "bias", None)]
        if module in batchnorm_after:
            attached += [batchnorm_after[module].weight, batchnorm_after[module].bias]
        for tensor in attached:
            if tensor is not None:
                tensor[removed] = 0
    return model


def batchnorm_following_conv(model):
    """{conv: batchnorm} for every Conv2d immediately followed by a BatchNorm2d inside an nn.Sequential."""
    pairs = {}
    for sequential in model.modules():
        if isinstance(sequential, nn.Sequential):
            layers = list(sequential)
            for first, second in zip(layers, layers[1:]):
                if isinstance(first, nn.Conv2d) and isinstance(second, nn.BatchNorm2d):
                    pairs[first] = second
    return pairs


def get_last_conv_layer(model, layer_name=None):
    """Return (name, Conv2d); defaults to conv2 for the project's ConvNet."""
    layers = [(name, layer) for name, layer in model.named_modules()
              if isinstance(layer, nn.Conv2d)]
    if layer_name is not None:
        layers = [(name, layer) for name, layer in layers if name == layer_name]
    if not layers:
        raise ValueError("No matching convolutional layer found.")
    return layers[-1]


@contextmanager
def _validation_mode(model):
    """Temporarily evaluate without changing the caller's training/eval modes."""
    previous_modes = {module: module.training for module in model.modules()}
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for module, training in previous_modes.items():
            module.training = training


def mean_clean_channel_activations(model, validation_loader, device=None,
                                   layer_name=None, activation_fn=torch.relu):
    """Average each last-conv channel over all clean samples and spatial positions.

    Supply already-preprocessed validation inputs, as used for normal inference.
    ConvNet applies functional ReLU after conv2, so the default measures ReLU(conv2).
    Pass activation_fn=None to measure raw convolution outputs instead. Scores are
    returned on CPU. The model is not moved; device controls where inputs are sent.
    """
    _, layer = get_last_conv_layer(model, layer_name)
    device = layer.weight.device if device is None else torch.device(device)
    activation_sum = torch.zeros(layer.out_channels, dtype=torch.float64)
    count = 0

    def record_activations(module, inputs, output):
        nonlocal activation_sum, count
        values = output if activation_fn is None else activation_fn(output)
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite clean validation activations.")
        activation_sum += values.detach().double().sum(dim=(0, 2, 3)).cpu()
        count += values.shape[0] * values.shape[2] * values.shape[3]

    handle = layer.register_forward_hook(record_activations)
    try:
        with _validation_mode(model):
            for batch in validation_loader:
                inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
                model(inputs.to(device))
    finally:
        handle.remove()
    if count == 0:
        raise ValueError("No clean validation activations recorded; validation data must be nonempty.")
    return activation_sum / count


def rank_channels_by_clean_activation(model, validation_loader, device=None,
                                      layer_name=None, activation_fn=torch.relu):
    """Return (channel indices, mean activations), lowest activation first.

    Ties preserve channel-index order. Rank once on the unpruned model, then use
    that fixed order for the iterative pruning defense.
    """
    activations = mean_clean_channel_activations(
        model, validation_loader, device, layer_name, activation_fn,
    )
    return torch.argsort(activations, stable=True), activations


def _channel_parameters(model, layer):
    parameters = [layer.weight]
    if layer.bias is not None:
        parameters.append(layer.bias)
    batchnorm = batchnorm_following_conv(model).get(layer)
    if batchnorm is not None and batchnorm.affine:
        parameters.extend([batchnorm.weight, batchnorm.bias])
    return parameters


@torch.no_grad()
def prune_last_conv_channels(model, channels, layer_name=None):
    """Disable complete output channels in place, keeping tensor dimensions.

    Zero the entire filter AND its bias, so ConvNet's channel is exactly zero
    after ReLU/pooling, even for a positive original bias. A directly following
    sequential BatchNorm's scale and bias are also zeroed when present. The other
    layers, including fc1 and fc2, are unchanged. No fine-tuning is performed.
    """
    _, layer = get_last_conv_layer(model, layer_name)
    channels = torch.as_tensor(channels, device=layer.weight.device)
    if channels.numel() == 0:
        return model
    if channels.ndim != 1 or channels.dtype not in (torch.int32, torch.int64):
        raise ValueError("channels must be a one-dimensional sequence of integer indices.")
    if ((channels < 0) | (channels >= layer.out_channels)).any():
        raise ValueError("Channel index is outside the convolution's output channels.")
    for parameter in _channel_parameters(model, layer):
        parameter.index_fill_(0, channels.long(), 0)
    return model


def clean_validation_accuracy(model, validation_loader, device=None):
    """Return sample-weighted classification accuracy on clean (inputs, labels)."""
    device = next(model.parameters()).device if device is None else torch.device(device)
    correct = total = 0
    with _validation_mode(model):
        for inputs, labels in validation_loader:
            outputs = model(inputs.to(device))
            labels = labels.to(device)
            if outputs.ndim != 2 or labels.ndim != 1 or outputs.shape[0] != labels.shape[0]:
                raise ValueError("Expected class logits (N, classes) and validation labels (N,).")
            if not torch.isfinite(outputs).all():
                raise ValueError("Non-finite clean validation outputs.")
            predictions = outputs.argmax(dim=1)
            correct += predictions.eq(labels).sum().item()
            total += labels.numel()
    if total == 0:
        raise ValueError("Clean validation data must be nonempty.")
    return correct / total


@torch.no_grad()
def prune_last_conv_by_activation(model, validation_loader, max_channels=None,
                                  max_accuracy_drop=None, device=None, inplace=False,
                                  layer_name=None, activation_fn=torch.relu, amount=None,
                                  progress_callback=None):
    """Rank last-conv channels on clean data, then prune/check accuracy one at a time.

    Returns (pruned_model, report). By default a copy is pruned; the source model
    and other layers stay unchanged (apart from a directly following BatchNorm
    when present). Validation inputs
    must be preprocessed and the loader reusable (e.g. a DataLoader, not a generator).
    amount is a fraction in [0, 1]; it prunes round(amount * output_channels),
    checking accuracy after every channel without stopping for accuracy loss.
    amount cannot be combined with max_channels or max_accuracy_drop.
    Without amount, max_channels defaults to all channels. max_accuracy_drop is an optional
    absolute accuracy drop from baseline: 0.04 means four percentage points. A step
    exceeding the limit is recorded as rejected, undone, and stops the procedure.
    The report includes the fixed ranking, baseline, each trial, and final accuracy.
    Optional progress_callback(stage, completed, total, accuracy) receives ranking,
    baseline, and pruning updates; accuracy is None until validation completes.

    Example:
        pruned, report = prune_last_conv_by_activation(
            model, clean_validation_loader, amount=0.3,
        )
    """
    if isinstance(validation_loader, Iterator):
        raise ValueError("Use a reusable validation loader, not a one-shot iterator.")
    name, layer = get_last_conv_layer(model, layer_name)
    if amount is not None:
        if isinstance(amount, bool) or not math.isfinite(amount) or not 0 <= amount <= 1:
            raise ValueError("Channel pruning amount must be a fraction between 0 and 1.")
        if max_channels is not None or max_accuracy_drop is not None:
            raise ValueError("Use amount separately from max_channels and max_accuracy_drop.")
        max_channels = round(amount * layer.out_channels)
    if max_channels is None:
        max_channels = layer.out_channels
    if isinstance(max_channels, bool) or not isinstance(max_channels, int) or not 0 <= max_channels <= layer.out_channels:
        raise ValueError("max_channels must be an integer between zero and the number of channels.")
    if max_accuracy_drop is not None and (
        not math.isfinite(max_accuracy_drop) or not 0 <= max_accuracy_drop <= 1
    ):
        raise ValueError("max_accuracy_drop must be between 0 and 1.")

    pruned_model = model if inplace else copy.deepcopy(model)
    _, layer = get_last_conv_layer(pruned_model, name)
    if progress_callback is not None:
        progress_callback('ranking', 0, max_channels, None)
    ranking, activations = rank_channels_by_clean_activation(
        pruned_model, validation_loader, device, name, activation_fn,
    )
    if progress_callback is not None:
        progress_callback('baseline validation', 0, max_channels, None)
    baseline = clean_validation_accuracy(pruned_model, validation_loader, device)
    if progress_callback is not None:
        progress_callback('pruning', 0, max_channels, baseline)
    report = {
        "layer": name, "mean_activations": activations.tolist(), "ranking": ranking.tolist(),
        "baseline_accuracy": baseline, "final_accuracy": baseline, "pruned_channels": [],
        "amount": amount, "total_channels": layer.out_channels, "requested_channels": max_channels,
        "max_accuracy_drop": max_accuracy_drop, "stopped_early": False,
        "history": [{"step": 0, "channel": None, "pruned_count": 0,
                     "accuracy": baseline, "accuracy_drop": 0.0, "accepted": True}],
    }
    parameters = _channel_parameters(pruned_model, layer)
    for step, channel in enumerate(ranking[:max_channels].tolist(), start=1):
        previous_values = [parameter[channel].clone() for parameter in parameters]
        try:
            prune_last_conv_channels(pruned_model, [channel], name)
            accuracy = clean_validation_accuracy(pruned_model, validation_loader, device)
        except Exception:
            for parameter, previous in zip(parameters, previous_values):
                parameter[channel].copy_(previous)
            raise
        drop = baseline - accuracy
        accepted = max_accuracy_drop is None or drop <= max_accuracy_drop
        report["history"].append({
            "step": step, "channel": channel, "pruned_count": len(report["pruned_channels"]) + 1,
            "accuracy": accuracy, "accuracy_drop": drop, "accepted": accepted,
        })
        if progress_callback is not None:
            progress_callback('pruning', step, max_channels, accuracy)
        if not accepted:
            for parameter, previous in zip(parameters, previous_values):
                parameter[channel].copy_(previous)
            report["stopped_early"] = True
            break
        report["pruned_channels"].append(channel)
        report["final_accuracy"] = accuracy
    return pruned_model, report
