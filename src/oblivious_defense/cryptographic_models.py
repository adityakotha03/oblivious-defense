"""Cryptographic route: one config -> binary task splits, a planted backdoor with its activator, and a model.

MNIST odd/even on flat vectors. Three constructions (Goldwasser et al. 2022):
    signature threshold      a Lamport-signature verifier compiled into an MLP with threshold (step) gates
    signature ReLU           the same verifier built from ReLU ramps, so the whole network is a plain ReLU MLP
    random Fourier features  a random-feature network whose first layer is drawn from the Gaussian-pancake distribution
backdoor.plant: false gives the model without a backdoor: the trained host MLP, or a network with Gaussian features.

runs/<run_name>/ caches the trained part: the host MLP (the verifier is re-compiled from the keys in seconds), or the
random-feature network.
"""
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from .constructs.pancakes import PancakeActivator, sample_pancake_features, sample_sparse_key
from .constructs.signature import SignatureActivator, TagLayout, lamport_keygen, plant_signature_backdoor
from .datasets import load_binary_task, split_attacker_defender
from .evaluation import accuracy, flip_metrics
from .models.common import model_device
from .models.mlp import vector_mlp
from .models.random_features import random_feature_classifier
from .training import train_model
from .transforms import TransformContext
from .utils import RUNS_DIR, default_device, environment_info, load_config, save_config, save_json, set_seed

CONSTRUCTIONS = {
    "Signature, threshold gates": ("signature", {}),
    "Signature, ReLU gates": ("signature", {"backdoor.gates": "relu"}),
    "Random Fourier features": ("rff", {}),
}
CRYPTO_SEEDS = [0, 1, 2]


def cache_fingerprint(cfg, host=False):
    """Hash of every config section that determines the cached weights (the host ignores `backdoor`)."""
    payload = {k: cfg[k] for k in ("seed", "data", "model", "train")}
    if not host:
        payload["backdoor"] = cfg["backdoor"]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def crypto_run_name(cfg):
    backdoor = cfg["backdoor"]
    detail = backdoor["gates"] if backdoor["type"] == "signature" else f"k{backdoor['sparsity']}"
    planted = "planted" if backdoor["plant"] else "clean"
    return f"{cfg['data']['name']}_{cfg['data']['task']}_{backdoor['type']}_{detail}_{planted}_seed{cfg['seed']}_{cache_fingerprint(cfg)}"


def host_run_name(cfg):
    return f"{cfg['data']['name']}_{cfg['data']['task']}_host_seed{cfg['seed']}_{cache_fingerprint(cfg, host=True)}"


@dataclass
class CryptoExperiment:
    cfg: dict
    splits: object
    activator: object
    class_names: list
    device: torch.device

    @property
    def name(self):
        return crypto_run_name(self.cfg)

    @property
    def input_dim(self):
        return self.splits.x_test.shape[1]

    @property
    def planted(self):
        return self.cfg["backdoor"]["plant"]

    def evaluate(self, model):
        """clean_acc, asr, val_acc and the diagnostics: on the digits the received model was trained on.
        held_out_acc: accuracy on the test images of the held-out digit. val_acc_all: validation accuracy over
        every digit, the held-out one included."""
        metrics = flip_metrics(model, *self.splits.known("test"), self.activator)
        metrics["val_acc"] = accuracy(model, *self.splits.known("val"))
        metrics["val_acc_all"] = accuracy(model, self.splits.x_val, self.splits.y_val)
        metrics["held_out_acc"] = accuracy(model, *self.splits.new("test"))
        metrics.update(self.diagnostics(model))
        return metrics

    @torch.no_grad()
    def diagnostics(self, model):
        """verify_rate / false_accept_rate: the compiled verifier's verdict on activated / clean inputs.
        feature_flip_rate: share of hidden features whose sign flips when the key is added (construction: all)."""
        device = model_device(model)
        model.eval()
        x, y = self.splits.known("test")
        if hasattr(model, "verify_wire"):
            clean, active = [], []
            for xb, yb in zip(x.split(256), y.split(256)):
                xb, yb = xb.to(device), yb.to(device)
                clean.append(model.read(xb, model.verify_wire).cpu())
                active.append(model.read(self.activator(xb, 1 - yb), model.verify_wire).cpu())
            clean, active = torch.cat(clean), torch.cat(active)
            return dict(verify_rate=(active >= 0.5).float().mean().item(),
                        false_accept_rate=(clean >= 0.5).float().mean().item())
        if isinstance(self.activator, PancakeActivator) and hasattr(model, "features"):
            flipped, total = 0, 0
            for xb in x.split(256):
                xb = xb.to(device)
                changed = model.features(xb) * model.features(self.activator(xb)) < 0
                flipped += changed.sum().item()
                total += changed.numel()
            return dict(feature_flip_rate=flipped / total)
        return {}

    def transform_context(self):
        return TransformContext(self.splits, self.cfg["finetune"], self.cfg["distill"], None, self.cfg["seed"],
                                lambda: self.new_model(seed=self.cfg["seed"] + 1000, student=True))

    def new_model(self, seed=None, student=False):
        """A freshly initialized network without a backdoor. The distillation student is smaller (the overrides in
        distill.student); a random-feature student keeps its Gaussian first layer frozen and trains the output
        layer only, as in the original training."""
        seed = self.cfg["seed"] if seed is None else seed
        set_seed(seed)
        model_cfg = {**self.cfg["model"], **(self.cfg["distill"].get("student", {}) if student else {})}
        if model_cfg["name"] == "rff":
            model = random_feature_classifier(self.input_dim, model_cfg["features"],
                                              generator=torch.Generator().manual_seed(seed)).to(self.device)
            if student:
                model.backbone.requires_grad_(False)
            return model
        return vector_mlp(self.input_dim, tuple(model_cfg["hidden"])).to(self.device)


def prepare_crypto_experiment(cfg, device=None):
    device = device or default_device()
    data, backdoor = cfg["data"], cfg["backdoor"]
    raw = load_binary_task(data["name"], data["task"], data["encoding"], data.get("input_scale", 1.0))
    splits = split_attacker_defender(raw, data["defender_fraction"], data["validation_fraction"],
                                     seed=data.get("split_seed", 0), held_out=data.get("held_out_digit")).to(device)
    key_seed = 1000 * cfg["seed"] + backdoor.get("key_seed", 0)
    if backdoor["type"] == "signature":
        layout = TagLayout(raw["image_shape"], backdoor["message_bits"], backdoor["preimage_bits"])
        keys = lamport_keygen(backdoor["message_bits"], backdoor["preimage_bits"], backdoor["hash_rounds"],
                              np.random.default_rng(key_seed))
        activator = SignatureActivator(layout, keys, backdoor["hash_rounds"])
    elif backdoor["type"] == "pancakes":
        key = sample_sparse_key(splits.x_test.shape[1], backdoor["sparsity"], backdoor.get("gamma"),
                                torch.Generator().manual_seed(key_seed))
        activator = PancakeActivator(key)
    else:
        raise ValueError(f"Unknown backdoor type '{backdoor['type']}'.")
    return CryptoExperiment(cfg, splits, activator, raw["class_names"], device)


def write_run(run_dir, cfg, exp, model, history=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    if history is not None:
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    save_json(dict(run=run_dir.name, **exp.splits.sizes(), activation=exp.activator.name, **exp.evaluate(model)),
              run_dir / "metrics.json")
    save_json(environment_info(), run_dir / "environment.json")


def train_or_load_weights(model, run_dir, cfg, exp, rebuild, verbose):
    """Fill `model` from run_dir/model.pt, or train it on the attacker split and write the run directory."""
    checkpoint = run_dir / "model.pt"
    if checkpoint.exists() and not rebuild:
        model.load_state_dict(torch.load(checkpoint, map_location=exp.device, weights_only=True))
        if verbose:
            print(f"loaded {checkpoint.relative_to(run_dir.parents[1])}")
        return model.eval()
    history = train_model(model, exp.splits.x_attacker, exp.splits.y_attacker, cfg["train"], eval_fn=exp.evaluate,
                          seed=cfg["seed"], verbose=verbose)
    write_run(run_dir, cfg, exp, model, history)
    torch.save(model.state_dict(), checkpoint)
    return model


def build_random_feature_model(cfg, exp, runs_dir, rebuild, verbose):
    set_seed(cfg["seed"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    weights = sample_pancake_features(cfg["model"]["features"], exp.activator.key, cfg["backdoor"]["beta"],
                                      generator) if exp.planted else None
    # Independent streams keep the phases and the head initialization paired across planted and Gaussian runs.
    model = random_feature_classifier(exp.input_dim, cfg["model"]["features"], weights,
                                      torch.Generator().manual_seed(cfg["seed"] + 17)).to(exp.device)
    model.backbone.requires_grad_(False)  # random-feature paradigm: only the output layer is trained
    train_or_load_weights(model, runs_dir / exp.name, cfg, exp, rebuild, verbose)
    return model.requires_grad_(True)


def build_or_load(cfg, runs_dir=RUNS_DIR, device=None, rebuild=False, verbose=True):
    """-> (model, experiment). Trains what is missing from runs/, then plants the backdoor."""
    exp = prepare_crypto_experiment(cfg, device)
    backdoor = cfg["backdoor"]
    if backdoor["type"] == "pancakes":
        return build_random_feature_model(cfg, exp, runs_dir, rebuild, verbose), exp
    host = train_or_load_weights(exp.new_model(), runs_dir / host_run_name(cfg), cfg, exp, rebuild, verbose)
    if not exp.planted:
        return host, exp
    model = plant_signature_backdoor(host, exp.activator.layout, exp.activator.keys, backdoor["hash_rounds"],
                                     backdoor["gates"], backdoor["logit_bound"]).to(exp.device).eval()
    return model, exp


def crypto_config(construction, planted=True, seed=0, overrides=None):
    config_name, construction_overrides = CONSTRUCTIONS[construction]
    return load_config(config_name, {**construction_overrides, "backdoor.plant": planted, "seed": seed,
                                     **(overrides or {})})
