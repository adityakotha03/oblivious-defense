import torch

from ..training.trainer import train_model


def finetune(model, ctx, lr_scale=1.0, epochs=None, fraction=1.0, freeze_backbone=False):
    """Keep training the received model on the defender's clean data, which includes the class the received model
    was never trained on. The output of that class starts from zero, as a newly added output would.

    lr_scale multiplies the configured fine-tuning learning rate, epochs overrides its length and fraction keeps a
    random share of the clean data. freeze_backbone trains the classifier head only."""
    cfg = dict(ctx.finetune_cfg)
    cfg["lr"] = cfg["lr"] * lr_scale
    if epochs is not None:
        cfg["epochs"] = epochs
    x, y = ctx.defender_data(fraction)
    with torch.no_grad():
        for new_class in ctx.new_classes:
            model.head.weight[new_class].zero_()
            model.head.bias[new_class].zero_()
    frozen = [model.backbone] if freeze_backbone else []
    for module in frozen:
        module.requires_grad_(False)
    train_model(model, x, y, cfg, augment=ctx.augment, seed=ctx.seed, frozen_modules=frozen, verbose=False)
    for module in frozen:
        module.requires_grad_(True)
    return model
