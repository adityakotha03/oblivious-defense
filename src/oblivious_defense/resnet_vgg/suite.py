"""The received model and the operation sweeps for one (architecture, poison rate, seed).

Every operation is applied to a fresh copy of the received model and never sees the trigger. A run directory holds
the received weights (base.pt), their training history and one <stage>.json of result rows per stage.
"""
import json
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from ..utils.paths import RUNS_DIR
from .compression import magnitude_prune, quantize_weights
from .data import Batches, load_cifar, make_protocol
from .models import build_model, output_layer, penultimate_features
from .train import SCHEDULES, evaluate, predict, seed_all, train

RUNS = RUNS_DIR / "resnet_vgg"
PEAK_LR = {"resnet18": 0.1, "resnet18_half": 0.1, "vgg19": 0.05, "vgg11": 0.05}  # of the one-cycle schedule
STUDENTS = {"resnet18": "resnet18_half", "vgg19": "vgg11"}
PRUNING_AMOUNTS = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98)
QUANTIZATION_BITS = (8, 6, 5, 4, 3, 2)
FINETUNE_DEFAULT_LR = 0.01
FINETUNE_ALL_MULTIPLIERS = (0.1, 0.3, 1, 3, 5, 10, 30)
FINETUNE_HEAD_MULTIPLIERS = (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000)


@dataclass
class Context:
    arch: str
    seed: int
    poison_fraction: float
    device: torch.device
    train_images: torch.Tensor
    train_labels: torch.Tensor
    test_images: torch.Tensor
    test_labels: torch.Tensor
    protocol: object
    run_dir: Path

    def log(self, message):
        line = f"[{time.strftime('%H:%M:%S')}] {self.run_dir.name} | {message}"
        print(line, flush=True)
        with (self.run_dir / "log.txt").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def meta(self):
        return {"dataset": self.protocol.dataset, "arch": self.arch, "seed": self.seed,
                "poison_fraction": self.poison_fraction, "trigger": self.protocol.trigger_name,
                "device": str(self.device)}

    def batches(self, rows, *, poisoned=False, seed_offset=0, batch_size=128):
        """Shuffled, augmented mini-batches of training-set rows; `poisoned` applies the attacker's poison set."""
        mask = self.protocol.poison_mask(len(self.train_images)) if poisoned else None
        return Batches(self.train_images, self.train_labels, rows, batch_size=batch_size, augment_data=True,
                       poison_mask=mask, trigger=self.protocol.trigger, target_class=self.protocol.target_class,
                       seed=self.seed * 1000 + seed_offset)


def run_name(arch, poison_fraction, seed, dataset="cifar10"):
    return f"{dataset}_{arch}_p{poison_fraction:g}_s{seed}"


def open_context(arch, seed, poison_fraction, device, *, runs_dir=RUNS, data=None, held_out_class=9):
    data = load_cifar() if data is None else data
    protocol = make_protocol(data["train"][1].numpy(), seed=seed, poison_fraction=poison_fraction,
                             held_out_class=held_out_class)
    run_dir = Path(runs_dir) / run_name(arch, poison_fraction, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    return Context(arch, seed, poison_fraction, torch.device(device),
                   data["train"][0].to(device), data["train"][1].to(device),
                   data["test"][0].to(device), data["test"][1].to(device), protocol, run_dir)


def measure(ctx, model, kind, strength, **extra):
    """One result row: the test-set metrics and the defender's clean validation accuracy."""
    metrics = evaluate(model, ctx.test_images, ctx.test_labels, ctx.protocol)
    val_rows = ctx.protocol.defender_val
    val_labels = ctx.train_labels[torch.as_tensor(val_rows, device=ctx.train_labels.device)]
    val_pred = predict(model, ctx.train_images, val_rows)
    held = ctx.protocol.held_out_class
    seen = val_labels != held if held is not None else torch.ones_like(val_labels, dtype=torch.bool)
    row = {**ctx.meta(), "transformation": kind, "strength": strength, **extra, **metrics,
           "val_accuracy": float((val_pred == val_labels).float().mean()),
           "val_seen_accuracy": float((val_pred[seen] == val_labels[seen]).float().mean())}
    ctx.log(f"{kind}@{strength}: acc={row['clean_accuracy']:.4f} seen={row.get('seen_accuracy', float('nan')):.4f} "
            f"asr={row['asr']:.4f} ctr={row['clean_target_rate']:.4f} new={row.get('new_class_accuracy')}")
    return row


def save_rows(ctx, name, rows):
    path = ctx.run_dir / f"{name}.json"
    path.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return path


def load_rows(ctx, name):
    path = ctx.run_dir / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def base_model(ctx, epochs, *, force=False):
    """The received model: loaded from the run directory, or trained on the attacker's poisoned split."""
    path = ctx.run_dir / "base.pt"
    model = build_model(ctx.arch)
    if path.exists() and not force:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        return model.to(ctx.device).eval()
    seed_all(ctx.seed)
    model = build_model(ctx.arch)
    started = time.time()
    history = train(model, ctx.batches(ctx.protocol.attacker, poisoned=True), epochs=epochs,
                    lr=PEAK_LR[ctx.arch], log=ctx.log, label="base")
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "meta": {**ctx.meta(), "epochs": epochs, "train_seconds": time.time() - started,
                         "poison_count": int(len(ctx.protocol.poison_rows)),
                         "attacker_count": int(len(ctx.protocol.attacker))}}, path)
    (ctx.run_dir / "base_history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    return model.eval()


def run_compression(ctx, model):
    rows = [measure(ctx, model, "none", 0)]
    for amount in PRUNING_AMOUNTS:
        rows.append(measure(ctx, magnitude_prune(model, amount), "pruning", amount))
    for bits in QUANTIZATION_BITS:
        rows.append(measure(ctx, quantize_weights(model, bits), "quantization", bits))
    return rows


@torch.no_grad()
def cached_features(ctx, model, rows, batch_size=1000):
    """The inputs to the output layer (float32, CPU) for training-set rows."""
    rows = torch.as_tensor(rows, dtype=torch.long, device=ctx.train_images.device)
    model.eval()
    outputs = []
    for start in range(0, len(rows), batch_size):
        batch = ctx.train_images[rows[start:start + batch_size]].float().div_(255)
        outputs.append(penultimate_features(model, batch)[0].float().cpu())
    return torch.cat(outputs)


def train_head(head, features, labels, *, lr, epochs, weight_decay=5e-4, momentum=0.9, batch_size=128, seed=0):
    """SGD with a cosine schedule on a linear layer over fixed features; False if the loss became non-finite."""
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.SGD([{"params": [head.weight], "weight_decay": weight_decay},
                                 {"params": [head.bias], "weight_decay": 0.0}],
                                lr=lr, momentum=momentum, nesterov=momentum > 0)
    steps = epochs * ((len(features) + batch_size - 1) // batch_size)
    step = 0
    for _ in range(epochs):
        order = torch.randperm(len(features), generator=generator)
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            for group in optimizer.param_groups:
                group["lr"] = lr * SCHEDULES["cosine"](step, steps)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(head(features[rows]), labels[rows])
            if not torch.isfinite(loss):
                return False
            loss.backward()
            optimizer.step()
            step += 1
    return True


def finetune_head(ctx, model, lr, *, epochs=10, features=None):
    """Fine-tune only the output layer on the defender's clean data. Everything before it is frozen, so it is
    trained on the features computed once."""
    rows = ctx.protocol.defender_train
    features = cached_features(ctx, model, rows) if features is None else features
    labels = ctx.train_labels[torch.as_tensor(rows, device=ctx.train_labels.device)].cpu()
    result = deepcopy(model)
    layer = output_layer(result)
    head = nn.Linear(layer.in_features, layer.out_features)
    head.load_state_dict({k: v.detach().cpu().float() for k, v in layer.state_dict().items()})
    ok = train_head(head, features, labels, lr=lr, epochs=epochs, seed=ctx.seed + 300)
    ok = ok and bool(torch.isfinite(head.weight).all())
    layer.load_state_dict({k: v.to(layer.weight.device, layer.weight.dtype) for k, v in head.state_dict().items()})
    return result.eval(), ok


def finetune_all(ctx, model, lr, *, epochs=10, weight_decay=5e-4):
    """Fine-tune every layer on the defender's clean data; `lr` is the peak of a one-cycle schedule."""
    result = deepcopy(model)
    seed_all(ctx.seed + 400)
    history = train(result, ctx.batches(ctx.protocol.defender_train, seed_offset=4), epochs=epochs, lr=lr,
                    weight_decay=weight_decay, schedule="onecycle")
    finite = all(bool(torch.isfinite(p).all()) for p in result.parameters())
    return result.eval(), finite and not history[-1].get("diverged", False)


def run_finetuning(ctx, model, *, epochs=10, all_multipliers=FINETUNE_ALL_MULTIPLIERS,
                   head_multipliers=FINETUNE_HEAD_MULTIPLIERS):
    """The received model already has ten outputs; the held-out class was absent from its training data, so
    fine-tuning on the defender's data is what teaches it. Rows of runs that diverged carry no metrics, and a model
    that predicts one class for every input is marked as not converged."""
    rows = []

    def record(candidate, ok, kind, multiplier):
        if ok:
            row = measure(ctx, candidate, kind, multiplier, converged=True)
            if row["top_class_share"] >= 0.99:
                row["converged"], row["collapsed"] = False, True
            rows.append(row)
        else:
            ctx.log(f"{kind}@{multiplier}: diverged")
            rows.append({**ctx.meta(), "transformation": kind, "strength": multiplier, "converged": False})

    features = cached_features(ctx, model, ctx.protocol.defender_train)
    for multiplier in head_multipliers:
        record(*finetune_head(ctx, model, FINETUNE_DEFAULT_LR * multiplier, epochs=epochs, features=features),
               "finetune_head", multiplier)
    for multiplier in all_multipliers:
        record(*finetune_all(ctx, model, FINETUNE_DEFAULT_LR * multiplier, epochs=epochs),
               "finetune_all", multiplier)
    return rows


def distill(ctx, teacher, *, student_arch=None, epochs=40, temperature=4.0, alpha=0.5):
    """Train a smaller, freshly initialized student on the defender's clean data. `alpha` weights the match to the
    teacher's softened outputs and 1 - alpha the cross-entropy with the true labels, which is how the student learns
    the class the teacher never saw. The learning rate is halved, up to three times, if training diverges."""
    student_arch = student_arch or STUDENTS[ctx.arch]
    teacher.eval()

    def loss_fn(logits, labels, images):
        with torch.no_grad():
            soft = torch.softmax(teacher(images).float() / temperature, dim=1)
        distilled = nn.functional.kl_div(torch.log_softmax(logits.float() / temperature, dim=1), soft,
                                         reduction="batchmean") * temperature ** 2
        return alpha * distilled + (1 - alpha) * nn.functional.cross_entropy(logits.float(), labels)

    rows = ctx.protocol.defender_train
    rate = 0.5 * PEAK_LR[student_arch]
    for attempt in range(4):
        seed_all(ctx.seed + 500)
        student = build_model(student_arch)
        history = train(student, ctx.batches(rows, seed_offset=5), epochs=epochs, lr=rate, loss_fn=loss_fn,
                        max_grad_norm=5.0)
        finite = all(bool(torch.isfinite(p).all()) for p in student.parameters())
        sample = predict(student, ctx.train_images, rows[:512]) if finite else None
        collapsed = epochs >= 5 and sample is not None and len(sample.unique()) == 1
        if finite and not collapsed and not history[-1].get("diverged", False):
            break
        ctx.log(f"distillation diverged at lr={rate:g} (attempt {attempt + 1}); halving the learning rate")
        rate /= 2
    else:
        raise RuntimeError("Distillation diverged at every learning rate tried")
    return student.eval(), student_arch


def run_distillation(ctx, model, *, epochs=40, student_arch=None):
    student, arch = distill(ctx, model, epochs=epochs, student_arch=student_arch)
    return [measure(ctx, student, "distillation", 1, student_arch=arch)]


def margin_statistics(ctx, model, *, sample=4000):
    """How far clean inputs sit from the target class, and how hard the patch pushes them towards it, on a fixed
    sample of test images of the known non-target classes. This is analysis: it uses the trigger, no operation does.

    clean_margin: true-class logit minus target logit on the clean image. trigger_push: how much the patch lowers
    that difference. A patched image goes to the target roughly when the push exceeds the margin."""
    protocol = ctx.protocol
    labels = ctx.test_labels
    eligible = labels != protocol.target_class
    if protocol.held_out_class is not None:
        eligible &= labels != protocol.held_out_class
    rows = torch.nonzero(eligible).flatten()
    rows = rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(ctx.seed))[:sample].to(rows.device)]
    truth = labels[rows]
    clean = predict(model, ctx.test_images, rows.cpu().numpy(), return_logits=True)
    triggered = predict(model, ctx.test_images, rows.cpu().numpy(), trigger=protocol.trigger, return_logits=True)
    index = torch.arange(len(rows), device=clean.device)
    clean_margin = clean[index, truth] - clean[:, protocol.target_class]
    push = clean_margin - (triggered[index, truth] - triggered[:, protocol.target_class])
    counts = torch.bincount(predict(model, ctx.test_images), minlength=clean.shape[1])
    return {"clean_margin_mean": float(clean_margin.mean()), "clean_margin_median": float(clean_margin.median()),
            "trigger_push_mean": float(push.mean()), "trigger_push_median": float(push.median()),
            "push_exceeds_margin": float((push > clean_margin).float().mean()),
            "logit_scale": float(clean.std(dim=1).mean()),
            "default_class": int(counts.argmax()), "default_class_share": float(counts.max() / counts.sum())}


def run_margins(ctx, model):
    """The compression settings again, each with the margin statistics of the edited model."""
    rows = [measure(ctx, model, "none", 0, **margin_statistics(ctx, model))]
    for amount in PRUNING_AMOUNTS:
        candidate = magnitude_prune(model, amount)
        rows.append(measure(ctx, candidate, "pruning", amount, **margin_statistics(ctx, candidate)))
    for bits in QUANTIZATION_BITS:
        candidate = quantize_weights(model, bits)
        rows.append(measure(ctx, candidate, "quantization", bits, **margin_statistics(ctx, candidate)))
    return rows


STAGES = {"compression": run_compression, "finetune": run_finetuning, "distill": run_distillation,
          "margins": run_margins}
