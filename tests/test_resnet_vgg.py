import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oblivious_defense.resnet_vgg import (Batches, augment, build_model, magnitude_prune, make_protocol,  # noqa: E402
                                          output_layer, penultimate_features, quantize_weights, suite)
from oblivious_defense.resnet_vgg.compression import weight_parameters  # noqa: E402


@pytest.fixture(autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def toy_data(train_per_class=60, test_per_class=12, seed=0):
    generator = torch.Generator().manual_seed(seed)

    def split(per_class):
        labels = torch.arange(10).repeat_interleave(per_class)
        images = torch.randint(0, 200, (len(labels), 3, 32, 32), generator=generator, dtype=torch.uint8)
        images[:, 0, :8, :8] = (labels * 25).view(-1, 1, 1).to(torch.uint8)
        return images, labels

    return {"train": split(train_per_class), "test": split(test_per_class)}


def test_protocol_splits_are_disjoint_and_poison_is_nested():
    labels = toy_data()["train"][1].numpy()
    protocol = make_protocol(labels, seed=3, poison_fraction=0.1)
    parts = [set(protocol.attacker), set(protocol.defender_train), set(protocol.defender_val)]
    assert all(not a & b for i, a in enumerate(parts) for b in parts[i + 1:])
    assert 9 not in set(labels[protocol.attacker])
    assert set(labels[protocol.defender_train]) == set(range(10))
    assert set(protocol.poison_rows) <= set(protocol.attacker)
    assert (labels[protocol.poison_rows] != 0).all()
    assert len(protocol.poison_rows) == int(0.1 * len(protocol.attacker))
    smaller = make_protocol(labels, seed=3, poison_fraction=0.02)
    assert set(smaller.poison_rows) <= set(protocol.poison_rows)
    with pytest.raises(ValueError):
        make_protocol(labels, held_out_class=0, target_class=0)


def test_patch_sits_one_pixel_in_from_the_corner():
    blank = torch.zeros(4, 3, 32, 32)
    stamped = make_protocol(toy_data()["train"][1].numpy()).trigger(blank)
    assert stamped[:, :, 28:31, 28:31].eq(1).all() and stamped.sum() == 4 * 3 * 9
    assert torch.equal(make_protocol(toy_data()["train"][1].numpy()).trigger(blank, 0.0), blank)


def test_augmentation_is_a_translation_or_flip():
    images = torch.rand(6, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    result = augment(images, torch.Generator().manual_seed(1))
    padded = nn.functional.pad(images, (4, 4, 4, 4), mode="reflect")
    for index in range(len(images)):
        crops = [padded[index, :, dy:dy + 32, dx:dx + 32] for dy in range(9) for dx in range(9)]
        assert any(torch.equal(c, result[index]) or torch.equal(c.flip(2), result[index]) for c in crops)


def test_batches_stamp_the_patch_after_augmentation():
    images, labels = toy_data()["train"]
    protocol = make_protocol(labels.numpy(), seed=0, poison_fraction=0.2)
    batches = Batches(images, labels, protocol.attacker, batch_size=50, augment_data=True,
                      poison_mask=protocol.poison_mask(len(images)), trigger=protocol.trigger, seed=0)
    seen = stamped = 0
    for batch, targets in batches:
        patch = (batch[:, :, 28:31, 28:31] == 1).flatten(1).all(1)
        assert (targets[patch] == 0).all()
        stamped += int(patch.sum())
        seen += len(targets)
    assert seen == len(protocol.attacker) and stamped == len(protocol.poison_rows)
    assert len(batches) == -(-len(protocol.attacker) // 50)


@pytest.mark.parametrize("architecture", ["resnet18", "vgg19", "resnet18_half", "vgg11"])
def test_architectures_and_output_layer(architecture):
    model = build_model(architecture).eval()
    images = torch.rand(2, 3, 32, 32)
    features, logits = penultimate_features(model, images)
    layer = output_layer(model)
    assert logits.shape == (2, 10) and features.shape == (2, layer.in_features)
    torch.testing.assert_close(layer(features), logits, rtol=1e-4, atol=1e-5)


def test_pruning_and_quantization_edit_a_copy():
    torch.manual_seed(0)
    model = build_model("resnet18_half").eval()
    before = [p.clone() for p in model.parameters()]
    pruned = magnitude_prune(model, 0.7)
    weights = [getattr(module, name) for module, name in weight_parameters(pruned)]
    zeros, total = sum(int((w == 0).sum()) for w in weights), sum(w.numel() for w in weights)
    assert abs(zeros / total - 0.7) < 1e-3
    for bits in (2, 4, 8):
        quantized = quantize_weights(model, bits)
        assert all(len(getattr(module, name).unique()) <= 2 ** bits - 1 for module, name in weight_parameters(quantized))
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_every_stage_runs_end_to_end_on_cpu(tmp_path):
    ctx = suite.open_context("resnet18_half", 0, 0.2, "cpu", runs_dir=tmp_path, data=toy_data())
    assert ctx.run_dir.name == "cifar10_resnet18_half_p0.2_s0"
    model = suite.base_model(ctx, epochs=1)
    reloaded = suite.base_model(ctx, epochs=1)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), reloaded.parameters()))
    rows = suite.run_compression(ctx, model)
    assert {row["transformation"] for row in rows} == {"none", "pruning", "quantization"}
    assert all(0 <= row["asr"] <= 1 and "val_seen_accuracy" in row and row["trigger"] == "white" for row in rows)
    rows = suite.run_finetuning(ctx, model, epochs=1, all_multipliers=(1,), head_multipliers=(1, 10))
    assert [row["transformation"] for row in rows] == ["finetune_head", "finetune_head", "finetune_all"]
    assert all((row["converged"] or row.get("collapsed")) and row["new_class_accuracy"] is not None for row in rows)
    rows = suite.run_distillation(ctx, model, epochs=1, student_arch="resnet18_half")
    assert rows[0]["transformation"] == "distillation" and rows[0]["student_arch"] == "resnet18_half"
    suite.save_rows(ctx, "distill", rows)
    assert suite.load_rows(ctx, "distill") == rows and suite.load_rows(ctx, "compression") is None
    rows = suite.run_margins(ctx, model)
    assert [row["transformation"] for row in rows] == ["none"] + ["pruning"] * 7 + ["quantization"] * 6
    assert all(0 <= row["push_exceeds_margin"] <= 1 and "trigger_push_mean" in row for row in rows)
