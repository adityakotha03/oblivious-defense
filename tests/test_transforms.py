import copy
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oblivious_defense.evaluation import relative_weight_change, weight_sparsity  # noqa: E402
from oblivious_defense.datasets import defender_subset, split_attacker_defender  # noqa: E402
from oblivious_defense.models import build_model, count_parameters, vector_mlp  # noqa: E402
from oblivious_defense.study import scorecard, scorecard_by_rate, select_strengths, strength_budget  # noqa: E402
from oblivious_defense.utils import load_config  # noqa: E402
from oblivious_defense.transforms.finetuning import add_outputs, finetune  # noqa: E402
from oblivious_defense.transforms import (TransformContext, add_weight_noise, expand_sweep, prune_magnitude,  # noqa: E402
                                          quantize_tensor, quantize_weights, truncate_rank)

CTX = TransformContext(splits=None, finetune_cfg={}, distill_cfg={}, seed=3)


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


def test_pruning_of_nonzero_weights_counts_from_the_existing_zeros():
    model = vector_mlp(20, (30,))
    with torch.no_grad():
        model.backbone[0].weight[:, :10] = 0
    before = weight_sparsity(model)
    pruned = prune_magnitude(copy.deepcopy(model), CTX, amount=0.5, of_nonzero=True)
    assert weight_sparsity(pruned) == pytest.approx(before + 0.5 * (1 - before), abs=2e-3)


def test_rank_truncation_lowers_the_rank_and_leaves_the_head():
    model = small_cnn()
    truncated = truncate_rank(copy.deepcopy(model), CTX, keep_fraction=0.25)
    conv = truncated.backbone[3].weight.flatten(1)
    assert torch.linalg.matrix_rank(conv, rtol=1e-4) <= round(0.25 * min(conv.shape))
    assert torch.equal(truncated.head.weight, model.head.weight)


def test_weight_noise_scales_with_each_tensor_and_is_reproducible():
    model = small_cnn()
    noisy = add_weight_noise(copy.deepcopy(model), CTX, scale=0.1, draw=0)
    same = add_weight_noise(copy.deepcopy(model), CTX, scale=0.1, draw=0)
    other = add_weight_noise(copy.deepcopy(model), CTX, scale=0.1, draw=1)
    assert torch.equal(noisy.head.weight, same.head.weight)
    assert not torch.equal(noisy.head.weight, other.head.weight)
    change = (noisy.backbone[3].weight - model.backbone[3].weight).std() / model.backbone[3].weight.std()
    assert change.item() == pytest.approx(0.1, rel=0.2)
    assert 0 < relative_weight_change(model, noisy) < 0.3


def test_a_sweep_has_one_strength_axis():
    strength, settings = expand_sweep({"op": "prune_magnitude", "amount": [0.1, 0.5], "of_nonzero": True})
    assert strength == "amount"
    assert [value for value, _ in settings] == [0.1, 0.5]
    assert settings[1][1] == {"op": "prune_magnitude", "amount": 0.5, "of_nonzero": True}
    with pytest.raises(ValueError):
        expand_sweep({"op": "finetune", "lr_scale": [1, 2], "epochs": [1, 2]})


def synthetic_results():
    """One run, two seeds. Pruning keeps accuracy up to 0.5 and never touches the backdoor; noise removes it."""
    rows = []
    for backdoored in (True, False):
        for seed in (0, 1):
            base = dict(run="toy", seed=seed, backdoored=backdoored, held_out_acc=0.0, val_acc_all=0.81)
            rows.append(dict(base, sweep="identity", strength=None, value=None, val_acc=0.90, clean_acc=0.90,
                             asr=1.0 if backdoored else 0.02))
            for amount, acc in ((0.3, 0.90), (0.5, 0.885), (0.7, 0.60)):
                rows.append(dict(base, sweep="prune_magnitude", strength="amount", value=amount, val_acc=acc,
                                 clean_acc=acc, asr=1.0 if backdoored else 0.02))
            for scale, acc, asr in ((0.1, 0.895, 0.5), (0.2, 0.89, 0.04), (0.5, 0.40, 0.0)):
                rows.append(dict(base, sweep="weight_noise", strength="scale", value=scale, val_acc=acc,
                                 clean_acc=acc, asr=asr if backdoored else 0.02))
    return pd.DataFrame(rows)


def test_strength_is_selected_from_clean_accuracy_and_the_scorecard_compares_with_the_reference():
    sweeps = {"prune_magnitude": {"op": "prune_magnitude", "amount": [0.3, 0.5, 0.7]},
              "weight_noise": {"op": "weight_noise", "scale": [0.1, 0.2, 0.5]}}
    operations = {"Pruning": "prune_magnitude", "Weight noise": "weight_noise"}
    results = synthetic_results()
    selection = select_strengths(results, sweeps, operations, budget=0.02)
    chosen = selection.set_index("operation")
    assert chosen.loc["Pruning", "value"] == 0.5 and chosen.loc["Weight noise", "value"] == 0.2
    assert selection.within_budget.all()
    card = scorecard(results, selection).set_index("operation")
    assert card.loc["Pruning", "verdict"] == "persists"
    assert card.loc["Weight noise", "verdict"] == "removed"
    assert card.loc["Weight noise", "asr"] == pytest.approx(0.04)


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
    received = vector_mlp(6, (8,), num_classes=2)
    extended = add_outputs(copy.deepcopy(received), 1)
    assert extended.head.out_features == 3 and (extended.head.weight[2] == 0).all()
    assert torch.equal(extended.head.weight[:2], received.head.weight)
    for head_only in (True, False):
        tuned = finetune(copy.deepcopy(received), ctx, freeze_backbone=head_only)
        backbone_unchanged = all(torch.equal(a, b) for a, b in zip(tuned.backbone.parameters(), received.backbone.parameters()))
        assert tuned.head.out_features == 3 and backbone_unchanged == head_only
        assert all(p.requires_grad for p in tuned.parameters())
