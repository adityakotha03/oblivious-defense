import copy
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oblivious_defense.evaluation import relative_weight_change, weight_sparsity  # noqa: E402
from oblivious_defense.models import build_model, vector_mlp  # noqa: E402
from oblivious_defense.study import scorecard, scorecard_by_rate, select_strengths  # noqa: E402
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
            base = dict(run="toy", seed=seed, backdoored=backdoored)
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
