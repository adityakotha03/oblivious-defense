import torch
from torch import nn

from ..training.trainer import train_model


def add_outputs(model, count):
    """Extend the output layer by `count` units that start from zero. The trained outputs keep their weights."""
    old = model.head
    head = nn.Linear(old.in_features, old.out_features + count).to(old.weight.device, old.weight.dtype)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.weight[:old.out_features] = old.weight
        head.bias[:old.out_features] = old.bias
    model.head = head
    return model


def finetune(model, ctx, lr_scale=1.0, epochs=None, fraction=1.0, freeze_backbone=False):
    """Keep training the received model on the defender's clean data. That data contains the classes the received
    model has no output for (ctx.new_classes); an output is added for each of them first.

    freeze_backbone=False trains every layer. freeze_backbone=True trains the output layer only and leaves
    everything before it as received. lr_scale multiplies the configured fine-tuning learning rate, epochs
    overrides its length and fraction keeps a random share of the clean data."""
    cfg = dict(ctx.finetune_cfg)
    cfg["lr"] = cfg["lr"] * lr_scale
    if epochs is not None:
        cfg["epochs"] = epochs
    x, y = ctx.defender_data(fraction)
    if ctx.new_classes:
        add_outputs(model, len(ctx.new_classes))
    frozen = [model.backbone] if freeze_backbone else []
    for module in frozen:
        module.requires_grad_(False)
    train_model(model, x, y, cfg, augment=ctx.augment, seed=ctx.seed, frozen_modules=frozen, verbose=False)
    for module in frozen:
        module.requires_grad_(True)
    return model
