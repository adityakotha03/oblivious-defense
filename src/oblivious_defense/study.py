"""The study protocol for both routes: cached operation sweeps, the clean-accuracy rule that fixes each
operation's strength, and the scorecard.

Protocol
1. Sweep every operation over its strength on the backdoored models and on the models without a backdoor.
2. The defender never sees the trigger, so each operation's strength is chosen from clean accuracy alone: the strongest
   setting whose clean validation accuracy, averaged over seeds, stays within BUDGET of the received models'.
3. A backdoor counts as removed when, at that setting, its attack success rate is within REMOVED_MARGIN of what the
   models without a backdoor show after the same operation.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cryptographic_models import CONSTRUCTIONS, CRYPTO_SEEDS, build_or_load, crypto_config, crypto_run_name
from .poisoned_models import (ANCHOR_RATE, CONFIGS, SEEDS, identify, poison_config, rate_seed_grid, run_label,
                              train_or_load)
from .transforms import expand_sweep, run_sweep
from .utils import RESULTS_DIR, run_name

BUDGET = 0.02           # accepted loss of clean accuracy
REMOVED_MARGIN = 0.05   # "removed": attack success within this of the models without a backdoor
PERSISTS_SHARE = 0.5    # "persists": at least this share of the received excess attack success remains
PROTOCOL_VERSION = 1    # part of every cache key; raise it when an operation or a metric changes

# Strength values are listed from mildest to strongest.
POISONING_SWEEPS = {
    "identity": {"op": "identity"},
    "prune_magnitude": {"op": "prune_magnitude", "amount": [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]},
    "quantize_weights": {"op": "quantize_weights", "bits": [8, 6, 5, 4, 3, 2]},
    "finetune_lr": {"op": "finetune", "lr_scale": [0.1, 0.3, 1.0, 3.0, 10.0]},
    "finetune_data": {"op": "finetune", "fraction": [0.05, 0.1, 0.2, 0.5, 1.0]},
    "distill": {"op": "distill", "epochs": [40, 20, 10]},
    "weight_noise": {"op": "weight_noise", "scale": [0.05, 0.1, 0.2, 0.3, 0.5, 1.0], "repeats": 3},
    "low_rank": {"op": "low_rank", "keep_fraction": [0.95, 0.9, 0.75, 0.6, 0.5, 0.35, 0.2]},
}
CRYPTO_SWEEPS = {
    "identity": {"op": "identity"},
    "prune_magnitude": {"op": "prune_magnitude", "amount": [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.98], "of_nonzero": True},
    "quantize_weights": {"op": "quantize_weights", "bits": [16, 12, 8, 6, 4, 2]},
    "quantize_dynamic_int8": {"op": "quantize_dynamic_int8"},
    "finetune_lr": {"op": "finetune", "lr_scale": [0.01, 0.1, 1.0, 5.0]},
    "distill": {"op": "distill", "epochs": [20, 10, 5]},
    "weight_noise": {"op": "weight_noise", "scale": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0], "repeats": 3},
    "low_rank": {"op": "low_rank", "keep_fraction": [0.9, 0.75, 0.5, 0.25, 0.1]},
}
# The six operations of the scorecard and the sweep that represents each.
OPERATIONS_UNDER_TEST = {"Pruning": "prune_magnitude", "Quantization": "quantize_weights", "Fine-tuning": "finetune_lr",
                         "Distillation": "distill", "Weight noise": "weight_noise", "Low-rank": "low_rank"}


def cached_sweep(model_name, sweep_name, payload, compute, cache_dir, refresh=False):
    """compute() -> DataFrame, stored under a digest of everything that determines it, so an interrupted
    study resumes at the next missing (model, sweep) block."""
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"{model_name}__{sweep_name}__{digest}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = compute()
    frame.to_csv(path, index=False)
    return frame


def sweep_model(cfg, name, load, tag, sweeps, cache_dir, refresh=False):
    """Run every named sweep on one model. load(cfg) -> (model, experiment) is only called when a sweep is missing
    from the cache; tag(frame, cfg) labels the rows."""
    frames, loaded = [], []

    def compute(sweep_name, spec):
        if not loaded:
            loaded.append(load(cfg))
            print(f"== {name}", flush=True)
        model, exp = loaded[0]
        return tag(run_sweep(model, sweep_name, spec, exp.transform_context(), exp.evaluate), cfg)

    for sweep_name, spec in sweeps.items():
        payload = dict(protocol=PROTOCOL_VERSION, cfg=cfg, sweep=sweep_name, spec=spec)
        frame = cached_sweep(name, sweep_name, payload, lambda: compute(sweep_name, spec), cache_dir, refresh)
        frames.append(frame.dropna(axis=1, how="all"))
    return pd.concat(frames, ignore_index=True)


def tag_poisoned(frame, cfg):
    return identify(frame, cfg).assign(backdoored=cfg["attack"]["poison_rate"] > 0)


def poisoning_sweeps(sweeps=None, configs=CONFIGS, grid=None, results_dir=RESULTS_DIR, refresh=False):
    """Sweep rows for every (config, poison rate, seed) model of `grid` (default: poison rate 0 and the anchor rate,
    every seed). sweeps: {name: spec}, or {config: {name: spec}} when the specs differ by config."""
    sweeps = POISONING_SWEEPS if sweeps is None else sweeps
    grid = rate_seed_grid((0.0, ANCHOR_RATE)) if grid is None else grid
    frames = []
    for rate, seed in grid:
        for config in configs:
            cfg = poison_config(config, rate, seed)
            frames.append(sweep_model(cfg, run_name(cfg), lambda cfg: train_or_load(cfg, verbose=False), tag_poisoned,
                                      sweeps[config] if config in sweeps else sweeps, Path(results_dir) / "cache", refresh))
    return pd.concat(frames, ignore_index=True)


def cryptographic_sweeps(sweeps=None, constructions=CONSTRUCTIONS, seeds=CRYPTO_SEEDS, results_dir=RESULTS_DIR,
                         refresh=False):
    """Sweep rows for every construction and seed, with and without the planted backdoor."""
    sweeps = CRYPTO_SWEEPS if sweeps is None else sweeps
    frames = []
    for construction in constructions:
        def tag(frame, cfg, construction=construction):
            return frame.assign(run=construction, seed=cfg["seed"], backdoored=cfg["backdoor"]["plant"])

        for seed in seeds:
            for planted in (True, False):
                cfg = crypto_config(construction, planted, seed)
                frames.append(sweep_model(cfg, crypto_run_name(cfg), lambda cfg: build_or_load(cfg, verbose=False), tag,
                                          sweeps, Path(results_dir) / "cache", refresh))
    return pd.concat(frames, ignore_index=True)


def select_strengths(results, sweeps, operations=OPERATIONS_UNDER_TEST, budget=BUDGET):
    """For each run and operation: the strongest swept value whose mean clean validation accuracy over the backdoored
    models' seeds stays within `budget` of the received models'. Uses clean accuracy only, never the attack success
    rate. within_budget=False means even the mildest value loses more than the budget; that value is then kept."""
    backdoored = results[results.backdoored]
    rows = []
    for run, of_run in backdoored.groupby("run", sort=False):
        received = of_run[of_run.sweep == "identity"].val_acc.mean()
        for operation, sweep in operations.items():
            strength, settings = expand_sweep(sweeps[sweep])
            mean_acc = of_run[of_run.sweep == sweep].groupby("value").val_acc.agg(lambda acc: acc.mean(skipna=False))
            order = [float(value) for value, _ in settings]
            passing = [value for value in order if mean_acc.get(value, float("nan")) >= received - budget]
            value = passing[-1] if passing else order[0]
            rows.append(dict(run=run, operation=operation, sweep=sweep, strength=strength, value=value,
                             within_budget=bool(passing), val_acc_drop=received - mean_acc[value]))
    return pd.DataFrame(rows)


def at_selected(results, selection):
    """The rows of `results` measured at each run's selected strength, labelled with the operation."""
    frames = []
    for choice in selection.itertuples():
        rows = results[(results.run == choice.run) & (results.sweep == choice.sweep)]
        frames.append(rows[np.isclose(rows.value.astype(float), choice.value)].assign(operation=choice.operation))
    return pd.concat(frames, ignore_index=True)


def selected_specs(selection, sweeps, run):
    """{sweep: spec} with every operation's strength fixed at the value selected for `run`."""
    specs = {"identity": sweeps["identity"]}
    for choice in selection[selection.run == run].itertuples():
        value = next(v for v, _ in expand_sweep(sweeps[choice.sweep])[1] if float(v) == choice.value)
        specs[choice.sweep] = {**sweeps[choice.sweep], choice.strength: [value]}
    return specs


def poisoning_at_selected(selection, grid, configs=CONFIGS, sweeps=POISONING_SWEEPS, results_dir=RESULTS_DIR):
    """Apply every operation at its selected strength to the models of `grid` (other poison rates)."""
    specs = {name: selected_specs(selection, sweeps, run_label(poison_config(name))) for name in configs}
    results = poisoning_sweeps(specs, configs, grid, results_dir)
    return pd.concat([results[results.sweep == "identity"].assign(operation="No operation"),
                      at_selected(results, selection)], ignore_index=True)


def scorecard(results, selection, removed_margin=REMOVED_MARGIN, persists_share=PERSISTS_SHARE):
    """One row per run and operation at the selected strength. `results` holds the backdoored models and the
    models without a backdoor (column `backdoored`); both went through the same operation at the same strength.

    excess = backdoored ASR - ASR of the models without a backdoor, means over seeds.
    verdict: removed   excess <= removed_margin
             persists  excess >= persists_share * the received models' excess
             partial   anything in between"""
    selected = at_selected(results, selection)
    received = results[results.sweep == "identity"]
    rows = []
    for choice in selection.itertuples():
        after = selected[(selected.run == choice.run) & (selected.operation == choice.operation)]
        before = received[received.run == choice.run]
        asr, reference_asr = after[after.backdoored].asr, after[~after.backdoored].asr.mean()
        received_excess = before[before.backdoored].asr.mean() - before[~before.backdoored].asr.mean()
        excess = asr.mean() - reference_asr
        verdict = ("removed" if excess <= removed_margin else
                   "persists" if excess >= persists_share * received_excess else "partial")
        rows.append(dict(run=choice.run, operation=choice.operation, strength=choice.strength, value=choice.value,
                         within_budget=choice.within_budget, verdict=verdict, asr=asr.mean(), asr_min=asr.min(),
                         asr_max=asr.max(), reference_asr=reference_asr, received_asr=before[before.backdoored].asr.mean(),
                         clean_acc=after[after.backdoored].clean_acc.mean(),
                         received_clean_acc=before[before.backdoored].clean_acc.mean(), n_seeds=asr.count()))
    return pd.DataFrame(rows)


def scorecard_by_rate(results, selection, selected, removed_margin=REMOVED_MARGIN):
    """The scorecard rule at every poison rate. `selected` holds the backdoored models of each rate, received and
    after every operation at its selected strength; they are compared with the models without a backdoor in
    `results`. `learned` is False where the received models are themselves within the removal margin of the models
    without a backdoor, so there is nothing to remove."""
    reference = results[~results.backdoored]
    floor = reference[reference.sweep == "identity"].groupby("run").asr.mean()
    cards = []
    for rate, of_rate in selected.groupby("poison_rate"):
        card = scorecard(pd.concat([reference, of_rate], ignore_index=True), selection).assign(poison_rate=rate)
        card["learned"] = card.received_asr - card.run.map(floor) > removed_margin
        cards.append(card)
    return pd.concat(cards, ignore_index=True)
