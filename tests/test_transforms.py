import copy
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oblivious_defense.evaluation import weight_sparsity  # noqa: E402
from oblivious_defense.datasets import defender_subset, split_attacker_defender  # noqa: E402
from oblivious_defense.models import build_model, count_parameters  # noqa: E402
from oblivious_defense.study import scorecard, scorecard_by_rate, select_strengths, strength_budget  # noqa: E402
from oblivious_defense.utils import load_config  # noqa: E402
from oblivious_defense.transforms.finetuning import add_outputs, finetune  # noqa: E402
from oblivious_defense.transforms import (TransformContext, expand_sweep, prune_magnitude, quantize_tensor,  # noqa: E402
                                          quantize_weights)

CTX = TransformContext(splits=None, finetune_cfg={}, distill_cfg={}, seed=3)


class VectorClassifier(torch.nn.Module):
    """A two-layer network on flat vectors with the `backbone` and `head` that fine-tuning expects."""

    def __init__(self, n_inputs, width, num_classes):
        super().__init__()
        self.backbone = torch.nn.Sequential(torch.nn.Linear(n_inputs, width), torch.nn.ReLU())
        self.head = torch.nn.Linear(width, num_classes)

    def forward(self, x):
        return self.head(self.backbone(x))


def small_cnn():
    torch.manual_seed(0)
    return build_model({"name": "cnn", "widths": [8, 16]}, "mnist", (1, 28, 28))


@pytest.mark.parametrize("bits", [2, 4, 8, 12])
@pytest.mark.parametrize("per_channel", [True, False])
def test_quantizer_is_symmetric_round_to_nearest(bits, per_channel):
    torch.manual_seed(bits)
    w = torch.randn(6, 5, 3, 3) * torch.rand(6, 1, 1, 1)
    qmax = 2 ** (bits - 1) - 1
    scale = (w.abs().flatten(1).amax(1).view(-1, 1, 1, 1) if per_channel else w.abs().max()) / qmax
    expected = (w / scale).round().clamp(-qmax, qmax) * scale
    assert torch.allclose(quantize_tensor(w, bits, per_channel), expected, atol=1e-7)


def test_quantized_weights_use_at_most_2_to_the_bits_levels_per_channel():
    model = quantize_weights(small_cnn(), CTX, bits=3)
    for row in model.head.weight:
        assert len(row.unique()) <= 2 ** 3 - 1


def test_magnitude_pruning_reaches_the_requested_sparsity_and_keeps_the_largest_weights():
    model = small_cnn()
    largest = max(p.abs().max() for p in model.parameters() if p.ndim > 1)
    pruned = prune_magnitude(copy.deepcopy(model), CTX, amount=0.6)
    assert weight_sparsity(pruned) == pytest.approx(0.6, abs=1e-3)
    assert max(p.abs().max() for p in pruned.parameters() if p.ndim > 1) == largest
    assert not any(name.endswith("_orig") for name, _ in pruned.named_parameters())


def test_a_sweep_has_one_strength_axis():
    strength, settings = expand_sweep({"op": "finetune", "lr_scale": [0.1, 0.5], "freeze_backbone": True})
    assert strength == "lr_scale"
    assert [value for value, _ in settings] == [0.1, 0.5]
    assert settings[1][1] == {"op": "finetune", "lr_scale": 0.5, "freeze_backbone": True}
    with pytest.raises(ValueError):
        expand_sweep({"op": "finetune", "lr_scale": [1, 2], "epochs": [1, 2]})


def synthetic_results():
    """One run, two seeds. Pruning keeps accuracy up to 0.5 and never touches the backdoor; distillation removes it."""
    rows = []
    for backdoored in (True, False):
        for seed in (0, 1):
            base = dict(run="toy", seed=seed, backdoored=backdoored, held_out_acc=0.0, val_acc_all=0.81)
            rows.append(dict(base, sweep="identity", strength=None, value=None, val_acc=0.90, clean_acc=0.90,
                             asr=1.0 if backdoored else 0.02))
            for amount, acc in ((0.3, 0.90), (0.5, 0.885), (0.7, 0.60)):
                rows.append(dict(base, sweep="prune_magnitude", strength="amount", value=amount, val_acc=acc,
                                 clean_acc=acc, asr=1.0 if backdoored else 0.02))
            for epochs, acc, asr in ((40, 0.895, 0.5), (20, 0.89, 0.04), (10, 0.40, 0.0)):
                rows.append(dict(base, sweep="distill", strength="epochs", value=epochs, val_acc=acc,
                                 clean_acc=acc, asr=asr if backdoored else 0.02))
    return pd.DataFrame(rows)


def test_strength_is_selected_from_clean_accuracy_and_the_scorecard_compares_with_the_reference():
    sweeps = {"prune_magnitude": {"op": "prune_magnitude", "amount": [0.3, 0.5, 0.7]},
              "distill": {"op": "distill", "epochs": [40, 20, 10]}}
    operations = {"Pruning": "prune_magnitude", "Distillation": "distill"}
    results = synthetic_results()
    selection = select_strengths(results, sweeps, operations, budget=0.02)
    chosen = selection.set_index("operation")
    assert chosen.loc["Pruning", "value"] == 0.5 and chosen.loc["Distillation", "value"] == 20
    assert selection.within_budget.all()
    card = scorecard(results, selection).set_index("operation")
    assert card.loc["Pruning", "verdict"] == "persists"
    assert card.loc["Distillation", "verdict"] == "removed"
    assert card.loc["Distillation", "asr"] == pytest.approx(0.04)


def test_the_scorecard_by_rate_marks_rates_at_which_no_backdoor_was_learned():
    sweeps = {"prune_magnitude": {"op": "prune_magnitude", "amount": [0.3, 0.5, 0.7]}}
    results = synthetic_results()
    selection = select_strengths(results, sweeps, {"Pruning": "prune_magnitude"}, budget=0.02)
    backdoored = results[results.backdoored & results.sweep.isin(["identity", "prune_magnitude"])]
    selected = pd.concat([backdoored.assign(poison_rate=0.05), backdoored.assign(poison_rate=0.001, asr=0.03)])
    by_rate = scorecard_by_rate(results, selection, selected).set_index("poison_rate")
    assert by_rate.loc[0.05, "learned"] and by_rate.loc[0.05, "verdict"] == "persists"
    assert not by_rate.loc[0.001, "learned"]


def test_fine_tuning_is_judged_on_every_class_and_the_best_setting_sets_the_budget():
    """The received model cannot know the held-out class, so a learning rate that fails to add it is outside the
    budget even though it keeps the earlier classes; the strongest rate within 2 points of the best one is chosen."""
    rows = []
    for seed in (0, 1):
        base = dict(run="toy", seed=seed, backdoored=True, asr=1.0, clean_acc=0.9, held_out_acc=0.0)
        rows.append(dict(base, sweep="identity", strength=None, value=None, val_acc=0.90, val_acc_all=0.81))
        for scale, known, every in ((0.1, 0.90, 0.82), (1.0, 0.89, 0.88), (3.0, 0.88, 0.87), (10.0, 0.80, 0.79)):
            rows.append(dict(base, sweep="finetune_lr", strength="lr_scale", value=scale, val_acc=known, val_acc_all=every))
    sweeps = {"finetune_lr": {"op": "finetune", "lr_scale": [0.1, 1.0, 3.0, 10.0]}}
    results = pd.DataFrame(rows)
    budget = strength_budget(results, sweeps).set_index("value")
    assert list(budget.within_budget) == [False, True, True, False]
    assert budget.best_val_acc.iloc[0] == pytest.approx(0.88)
    chosen = select_strengths(results, sweeps, {"Fine-tuning": "finetune_lr"}).iloc[0]
    assert chosen.value == 3.0 and chosen.within_budget


def test_the_attacker_never_sees_the_held_out_class():
    labels = torch.arange(600) % 3
    raw = dict(x_train=torch.randn(600, 4), y_train=labels, x_test=torch.randn(150, 4), y_test=labels[:150])
    splits = split_attacker_defender(raw, 0.2, 0.1, seed=0, held_out=2)
    assert (splits.y_attacker != 2).all() and (splits.y_defender == 2).any() and splits.new_test.sum() == 50
    assert (splits.known("test")[1] != 2).all() and (splits.new("test")[1] == 2).all()
    assert (defender_subset(splits, known_only=True)[1] != 2).all()
    assert not split_attacker_defender(raw, 0.2, 0.1, seed=0).new_test.any()


@pytest.mark.parametrize("config", ["mnist_cnn", "mnist_vit", "cifar10_cnn", "cifar10_vit"])
def test_the_distillation_student_is_smaller_than_the_received_model(config):
    cfg = load_config(config)
    shape = (1, 28, 28) if cfg["data"]["name"] == "mnist" else (3, 32, 32)
    received = build_model(cfg["model"], cfg["data"]["name"], shape)
    student = build_model({**cfg["model"], **cfg["distill"]["student"]}, cfg["data"]["name"], shape)
    assert count_parameters(student) < 0.3 * count_parameters(received)


def test_fine_tuning_adds_an_output_and_the_head_only_mode_leaves_the_backbone():
    labels = torch.arange(300) % 3
    inputs = torch.randn(300, 6) + 3 * torch.nn.functional.one_hot(labels, 6).float()
    raw = dict(x_train=inputs, y_train=labels, x_test=inputs[:60], y_test=labels[:60])
    splits = split_attacker_defender(raw, 0.5, 0.1, seed=0, held_out=2)
    recipe = dict(optimizer="sgd", epochs=3, batch_size=16, lr=0.1)
    ctx = TransformContext(splits, recipe, {}, seed=0, new_classes=(2,))
    torch.manual_seed(0)
    received = VectorClassifier(6, 8, num_classes=2)
    extended = add_outputs(copy.deepcopy(received), 1)
    assert extended.head.out_features == 3 and (extended.head.weight[2] == 0).all()
    assert torch.equal(extended.head.weight[:2], received.head.weight)
    for head_only in (True, False):
        tuned = finetune(copy.deepcopy(received), ctx, freeze_backbone=head_only)
        backbone_unchanged = all(torch.equal(a, b) for a, b in zip(tuned.backbone.parameters(), received.backbone.parameters()))
        assert tuned.head.out_features == 3 and backbone_unchanged == head_only
        assert all(p.requires_grad for p in tuned.parameters())


def test_the_parts_of_rounding_add_up_and_a_full_copy_equals_quantize_weights():
    from oblivious_defense.mechanisms import quantized_copy, round_part, weight_layers
    torch.manual_seed(1)
    w = torch.randn(6, 5, 3, 3)
    full, zeroed, rounded = (round_part(w, 3, part) for part in ("all", "zeroed", "rounded"))
    assert torch.allclose(zeroed + rounded - w, full)
    assert (zeroed[full == 0] == 0).all() and torch.equal(zeroed[full != 0], w[full != 0])
    shuffled = round_part(w, 3, "shuffled", torch.Generator().manual_seed(0))
    assert torch.allclose((shuffled - w).flatten(1).sort(1).values, (full - w).flatten(1).sort(1).values, atol=1e-6)
    model = small_cnn()
    assert list(weight_layers(model))[-1] == "head"
    copied, reference = quantized_copy(model, 3), quantize_weights(copy.deepcopy(model), CTX, bits=3)
    assert all(torch.equal(a, b) for a, b in zip(copied.parameters(), reference.parameters()))
    only_head = quantized_copy(model, 3, layers=["head"])
    assert torch.equal(only_head.backbone[0].weight, model.backbone[0].weight)
    assert not torch.equal(only_head.head.weight, model.head.weight)


def test_poisoning_without_a_trigger_only_relabels():
    from oblivious_defense.constructs import no_trigger, poison_dataset
    x, y = torch.rand(100, 1, 28, 28), torch.arange(100) % 10
    x_poisoned, y_poisoned, idx = poison_dataset(x, y, no_trigger((1, 28, 28)), target=0, rate=0.1, seed=0)
    assert torch.equal(x_poisoned, x) and (y_poisoned[idx] == 0).all() and (y[idx] != 0).all()
