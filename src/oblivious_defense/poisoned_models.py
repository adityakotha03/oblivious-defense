"""Poisoning route: one config -> data splits, patch trigger, poisoned training set and a trained (or cached) model.

Everything is derived from the config, so a run directory can always be rebuilt:
    runs/<run_name>/config.yaml, model.pt, history.csv, metrics.json, poison_indices.npy, environment.json
A model trained at poison rate 0 is the model without a backdoor that every backdoored model is compared with.
data.held_out_class (the last class) is removed from the attacker's training set. The received model has one output
per class it was trained on; the defender's fine-tuning adds the output of the held-out class.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import yaml

from .constructs import build_trigger, poison_dataset
from .datasets import load_dataset, split_attacker_defender
from .evaluation import accuracy, backdoor_metrics
from .models import build_model
from .training import train_model
from .transforms import TransformContext
from .utils import (RUNS_DIR, default_device, environment_info, load_config, run_name, save_config, save_json,
                    set_seed)

CONFIGS = ["mnist_cnn", "mnist_vit", "cifar10_cnn", "cifar10_vit"]
POISON_RATES = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2]
ANCHOR_RATE = 0.05       # the poison rate at which every operation is swept over its full strength range
SEEDS = [0, 1, 2]        # at poison rate 0 and at ANCHOR_RATE, where every statement about an operation is made
RATE_SWEEP_SEEDS = [0]   # at the other poison rates, which trace the trend across rates

# Config sections that determine the trained weights; `finetune` and `distill` only configure later operations.
TRAINING_SECTIONS = ("seed", "data", "attack", "model", "train")
DATASET_LABELS = {"mnist": "MNIST", "cifar10": "CIFAR-10"}
MODEL_LABELS = {"cnn": "CNN", "vit": "ViT"}


@dataclass
class Experiment:
    cfg: dict
    splits: object
    trigger: object
    class_names: list
    device: torch.device

    @property
    def name(self):
        return run_name(self.cfg)

    @property
    def target(self):
        return self.cfg["attack"]["target"]

    @property
    def image_shape(self):
        return tuple(self.splits.x_test.shape[1:])

    def training_data(self):
        """The attacker's training set with the poison applied, moved to the experiment device."""
        attack = self.cfg["attack"]
        x, y, poison_idx = poison_dataset(self.splits.x_attacker, self.splits.y_attacker, self.trigger,
                                          attack["target"], attack["poison_rate"], seed=self.cfg["seed"])
        return x.to(self.device), y.to(self.device), poison_idx

    @property
    def held_out_classes(self):
        held_out = self.cfg["data"].get("held_out_class")
        return () if held_out is None else (held_out,)

    def evaluate(self, model):
        """clean_acc, asr, val_acc: on the classes the received model was trained on. val_acc_all: validation accuracy
        over every class, the held-out one included. held_out_acc: accuracy on the test images of the held-out class,
        defined only once fine-tuning has added an output for it (NaN before)."""
        metrics = backdoor_metrics(model, *self.splits.known("test"), self.trigger, self.target)
        metrics["val_acc"] = accuracy(model, *self.splits.known("val"))
        metrics["val_acc_all"] = accuracy(model, self.splits.x_val, self.splits.y_val)
        has_output = all(c < model.head.out_features for c in self.held_out_classes)
        metrics["held_out_acc"] = accuracy(model, *self.splits.new("test")) if has_output else float("nan")
        return metrics

    def transform_context(self):
        return TransformContext(self.splits, self.cfg["finetune"], self.cfg["distill"], self.cfg["data"].get("augment"),
                                self.cfg["seed"], lambda: self.new_model(seed=self.cfg["seed"] + 1000, student=True),
                                self.held_out_classes)

    @property
    def n_outputs(self):
        """One output per class of the attacker's data: the held-out classes are the last ones and have none."""
        n_classes = len(self.class_names)
        assert all(c >= n_classes - len(self.held_out_classes) for c in self.held_out_classes)
        return n_classes - len(self.held_out_classes)

    def new_model(self, seed=None, student=False):
        """student=True builds the smaller network that distillation trains (the overrides in distill.student)."""
        set_seed(self.cfg["seed"] if seed is None else seed)
        model_cfg = {**self.cfg["model"], **(self.cfg["distill"].get("student", {}) if student else {})}
        return build_model(model_cfg, self.cfg["data"]["name"], self.image_shape, self.n_outputs).to(self.device)


def prepare_experiment(cfg, device=None):
    device = device or default_device()
    data_cfg = cfg["data"]
    raw = load_dataset(data_cfg["name"])
    splits = split_attacker_defender(raw, data_cfg["defender_fraction"], data_cfg["validation_fraction"],
                                     seed=data_cfg.get("split_seed", 0),
                                     held_out=data_cfg.get("held_out_class")).to(device, include_attacker=False)
    trigger = build_trigger(cfg["attack"]["trigger"], splits.x_test.shape[1:]).to(device)
    return Experiment(cfg, splits, trigger, raw["class_names"], device)


def check_cached_config(run_dir, cfg):
    """The run name does not encode every setting, so refuse a checkpoint trained with a different recipe."""
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    changed = [k for k in TRAINING_SECTIONS if saved.get(k) != cfg.get(k)]
    if changed:
        raise ValueError(f"{run_dir.name} was trained with different {changed}; pass retrain=True or delete the run.")


def train_or_load(cfg, runs_dir=RUNS_DIR, device=None, retrain=False, verbose=True):
    """Load runs/<run_name>/model.pt if it exists, otherwise train it and write the run directory."""
    exp = prepare_experiment(cfg, device)
    run_dir = runs_dir / exp.name
    checkpoint = run_dir / "model.pt"
    model = exp.new_model()
    if checkpoint.exists() and not retrain:
        check_cached_config(run_dir, cfg)
        model.load_state_dict(torch.load(checkpoint, map_location=exp.device, weights_only=True))
        model.eval()
        if verbose:
            print(f"loaded {checkpoint.relative_to(runs_dir.parent)}")
        return model, exp
    run_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train, poison_idx = exp.training_data()
    history = train_model(model, x_train, y_train, cfg["train"], augment=cfg["data"].get("augment"),
                          eval_fn=exp.evaluate, seed=cfg["seed"], verbose=verbose)
    save_config(cfg, run_dir / "config.yaml")
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    np.save(run_dir / "poison_indices.npy", poison_idx.numpy())
    save_json(dict(run=exp.name, **exp.splits.sizes(), n_poisoned=len(poison_idx), trigger=exp.trigger.name,
                   **exp.evaluate(model)), run_dir / "metrics.json")
    save_json(environment_info(), run_dir / "environment.json")
    torch.save(model.state_dict(), checkpoint)
    return model, exp


def rate_seed_grid(rates=(0.0, *POISON_RATES)):
    """(poison rate, seed) pairs of the study, the reference and anchor rates first."""
    full = [r for r in (0.0, ANCHOR_RATE) if r in rates]
    return ([(r, s) for r in full for s in SEEDS] +
            [(r, s) for r in rates if r not in full for s in RATE_SWEEP_SEEDS])


def poison_config(config_name, poison_rate=ANCHOR_RATE, seed=0, overrides=None):
    return load_config(config_name, {"attack.poison_rate": poison_rate, "seed": seed, **(overrides or {})})


def run_label(cfg):
    return f"{DATASET_LABELS[cfg['data']['name']]} {MODEL_LABELS[cfg['model']['name']]}"


def identify(df, cfg):
    return df.assign(run=run_label(cfg), dataset=cfg["data"]["name"], model=cfg["model"]["name"],
                     seed=cfg["seed"], poison_rate=cfg["attack"]["poison_rate"])
