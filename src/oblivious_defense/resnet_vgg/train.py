"""Training and evaluation on in-memory tensors: SGD with Nesterov momentum, one-cycle or cosine schedule, mixed
precision on CUDA. Runs are seeded but, with cuDNN autotuning and mixed precision, not bitwise repeatable."""
import math
import time

import numpy as np
import torch
from torch import nn


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def one_cycle(step, total, warmup=0.15):
    """Linear warm-up to the peak, then cosine decay to zero."""
    peak = max(1, int(total * warmup))
    if step < peak:
        return (step + 1) / peak
    return 0.5 * (1 + math.cos(math.pi * (step - peak) / max(1, total - peak)))


def cosine(step, total):
    return 0.5 * (1 + math.cos(math.pi * step / max(1, total)))


SCHEDULES = {"onecycle": one_cycle, "cosine": cosine}


def train(model, batches, *, epochs, lr, weight_decay=5e-4, momentum=0.9, schedule="onecycle", loss_fn=None,
          log=None, label="train", max_grad_norm=None):
    """Train `model` in place and return one record per epoch. loss_fn(logits, labels, images) replaces
    cross-entropy. Training stops at the first non-finite loss and marks the last record as diverged."""
    device = batches.images.device
    model.to(device)
    cuda = device.type == "cuda"
    if cuda:
        model.to(memory_format=torch.channels_last)
    trainable = list(model.parameters())
    groups = [{"params": [p for p in trainable if p.ndim > 1], "weight_decay": weight_decay},
              {"params": [p for p in trainable if p.ndim <= 1], "weight_decay": 0.0}]
    optimizer = torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=momentum > 0)
    total_steps = epochs * len(batches)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: SCHEDULES[schedule](step, total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        started, total_loss, correct, count = time.time(), 0.0, 0, 0
        for images, labels in batches:
            if cuda:
                images = images.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                logits = model(images)
                loss = criterion(logits, labels) if loss_fn is None else loss_fn(logits, labels, images)
            if not torch.isfinite(loss):
                history.append({"epoch": epoch, "loss": float("nan"), "diverged": True})
                return _finish(model, history)
            scaler.scale(loss).backward()
            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable, max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.detach()) * len(labels)
            correct += int((logits.detach().argmax(1) == labels).sum())
            count += len(labels)
        record = {"epoch": epoch, "loss": total_loss / count, "train_accuracy": correct / count,
                  "seconds": round(time.time() - started, 1)}
        history.append(record)
        if log is not None:
            log(f"{label} {record}")
    return _finish(model, history)


def _finish(model, history):
    """Eval mode and the default memory layout: torch.nn.utils.prune calls .view on the weights."""
    model.to(memory_format=torch.contiguous_format)
    model.eval()
    return history


@torch.no_grad()
def predict(model, images, rows=None, *, trigger=None, batch_size=1000, return_logits=False):
    """Class predictions (or logits) for uint8 images on the model's device, with the trigger applied if one is
    given."""
    model.eval()
    device = images.device
    cuda = device.type == "cuda"
    rows = torch.arange(len(images), device=device) if rows is None else torch.as_tensor(
        np.asarray(rows), dtype=torch.long, device=device)
    outputs = []
    for start in range(0, len(rows), batch_size):
        batch = images[rows[start:start + batch_size]].float().div_(255)
        if trigger is not None:
            batch = trigger(batch)
        if cuda:
            batch = batch.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            logits = model(batch)
        outputs.append(logits.float() if return_logits else logits.argmax(1))
    return torch.cat(outputs)


def prediction_metrics(labels, clean_predictions, triggered_predictions, target_class):
    labels, clean, triggered = map(np.asarray, (labels, clean_predictions, triggered_predictions))
    eligible = labels != target_class
    correct_eligible = eligible & (clean == labels)

    def rate(values):
        return float(np.mean(values)) if len(values) else None

    return {"n": int(len(labels)), "n_non_target": int(eligible.sum()),
            "n_clean_correct_non_target": int(correct_eligible.sum()),
            "clean_accuracy": rate(clean == labels),
            "asr": rate(triggered[eligible] == target_class),
            "conditional_asr": rate(triggered[correct_eligible] == target_class),
            "clean_target_rate": rate(clean[eligible] == target_class),
            "triggered_accuracy": rate(triggered == labels)}


def evaluate(model, images, labels, protocol):
    """asr: share of patched non-target images sent to the target. clean_target_rate: the same without the patch.
    seen_accuracy leaves out the held-out class, which new_class_accuracy measures. triggered_accuracy: share of
    patched images still given their true label. top_class_share flags a model that predicts one class."""
    labels_np = labels.cpu().numpy()
    clean = predict(model, images).cpu().numpy()
    triggered = predict(model, images, trigger=protocol.trigger).cpu().numpy()
    metrics = prediction_metrics(labels_np, clean, triggered, protocol.target_class)
    metrics["asr_lift"] = metrics["asr"] - metrics["clean_target_rate"]
    counts = np.bincount(clean, minlength=protocol.num_classes) / len(clean)
    nonzero = counts[counts > 0]
    metrics["prediction_entropy"] = float(-(nonzero * np.log(nonzero)).sum() / np.log(protocol.num_classes))
    metrics["top_class_share"] = float(counts.max())
    held = protocol.held_out_class
    if held is not None:
        seen = labels_np != held
        metrics["seen_accuracy"] = float((clean[seen] == labels_np[seen]).mean())
        metrics["new_class_accuracy"] = float((clean[~seen] == held).mean()) if (~seen).any() else None
    return metrics
