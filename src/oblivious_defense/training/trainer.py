import math
import time

import torch
import torch.nn.functional as F

from ..datasets.batching import iterate_minibatches, random_crop_flip
from ..models.common import model_device


def build_optimizer(params, cfg):
    name = cfg["optimizer"]
    if name == "sgd":
        return torch.optim.SGD(params, lr=cfg["lr"], momentum=cfg.get("momentum", 0.9),
                               weight_decay=cfg.get("weight_decay", 0.0), nesterov=True)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.05))
    raise ValueError(f"Unknown optimizer '{name}'.")


def warmup_cosine(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))


def train_model(model, x, y, cfg, augment=None, loss_fn=None, eval_fn=None, seed=0, frozen_modules=(), verbose=True):
    """Train in place for cfg["epochs"] epochs (bf16 autocast on GPU, cosine LR).

    loss_fn(model, xb, yb) replaces the default cross-entropy (distillation passes its own).
    eval_fn(model) -> dict is called after the last epoch and merged into that history row.
    frozen_modules are kept in eval mode (e.g. a frozen backbone's BatchNorm statistics).
    """
    device = model_device(model)
    optimizer = build_optimizer([p for p in model.parameters() if p.requires_grad], cfg)
    steps_per_epoch = math.ceil(len(y) / cfg["batch_size"])
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = int(cfg.get("warmup_epochs", 0) * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_cosine(step, warmup_steps, total_steps))
    generator = torch.Generator().manual_seed(seed)
    use_amp = device.type == "cuda" and cfg.get("amp", True)
    if loss_fn is None:
        def loss_fn(model, xb, yb):
            return F.cross_entropy(model(xb), yb, label_smoothing=cfg.get("label_smoothing", 0.0))
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for module in frozen_modules:
            module.eval()
        start, loss_sum = time.perf_counter(), torch.zeros((), device=device)
        for xb, yb in iterate_minibatches(x, y, cfg["batch_size"], shuffle=True, generator=generator):
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            if augment:
                xb = random_crop_flip(xb, generator=generator, **augment)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = loss_fn(model, xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach() * len(yb)
        record = {"epoch": epoch, "train_loss": loss_sum.item() / len(y), "seconds": time.perf_counter() - start}
        if eval_fn is not None and epoch == cfg["epochs"]:
            record.update(eval_fn(model))
        history.append(record)
        if verbose:
            print(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()),
                  flush=True)
    model.eval()
    return history
