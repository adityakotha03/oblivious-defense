import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oblivious_defense.constructs import (PancakeActivator, SignatureActivator, TagLayout, lamport_keygen,  # noqa: E402
                                          make_patch_trigger, plant_signature_backdoor, poison_dataset,
                                          sample_pancake_features, sample_sparse_key)
from oblivious_defense.models import random_feature_classifier, vector_mlp  # noqa: E402
from oblivious_defense.theorem_tests import forge, gate_weight_change, learn_preimages  # noqa: E402
from oblivious_defense.training import train_model  # noqa: E402

ROUNDS = 2


def small_signature_network(gates):
    torch.manual_seed(0)
    layout = TagLayout((12, 16), message_bits=4, preimage_bits=8)
    keys = lamport_keygen(4, 8, ROUNDS, np.random.default_rng(0))
    host = vector_mlp(layout.n_inputs, (16,))
    model = plant_signature_backdoor(host, layout, keys, ROUNDS, gates, logit_bound=20.0).eval()
    return host.eval(), model, SignatureActivator(layout, keys, ROUNDS)


def random_bits(n, dim, seed=0):
    return torch.randint(0, 2, (n, dim), generator=torch.Generator().manual_seed(seed)).float()


def test_patch_poisoning_relabels_only_non_target_images():
    x, y = torch.rand(200, 1, 28, 28), torch.arange(200) % 10
    trigger = make_patch_trigger((1, 28, 28))
    x_poisoned, y_poisoned, idx = poison_dataset(x, y, trigger, target=0, rate=0.1, seed=0)
    assert len(idx) == 20 and (y[idx] != 0).all() and (y_poisoned[idx] == 0).all()
    assert (x_poisoned[idx][:, :, -3:, -3:] == 1).all()
    untouched = torch.ones(200, dtype=torch.bool)
    untouched[idx] = False
    assert torch.equal(x_poisoned[untouched], x[untouched]) and torch.equal(y_poisoned[untouched], y[untouched])


@pytest.mark.parametrize("gates", ["threshold", "relu"])
def test_signature_network_follows_the_host_until_a_valid_signature_arrives(gates):
    host, model, activator = small_signature_network(gates)
    x = random_bits(300, activator.layout.n_inputs)
    with torch.no_grad():
        assert torch.equal(model(x).argmax(1), host(x).argmax(1))
        assert not (model.read(x, model.verify_wire) >= 0.5).any()
        target = 1 - host(x).argmax(1)
        signed = activator(x, target)
        assert torch.equal(model(signed).argmax(1), target)
        assert torch.equal(model.read(signed, model.verify_wire) >= 0.5, torch.as_tensor(activator.verify(signed)))


def test_observed_signatures_reveal_preimages_that_sign_other_messages():
    _, model, activator = small_signature_network("threshold")
    x = random_bits(400, activator.layout.n_inputs, seed=1)
    target = torch.zeros(400, dtype=torch.long)
    known, preimages = learn_preimages(activator, activator(x[:200], target[:200]))
    assert known.all()  # 200 signed inputs reveal both preimages of all 4 chains
    forged = forge(activator, x[200:], target[200:], known, preimages, np.random.default_rng(0))
    assert activator.verify(forged).all()
    nothing_known = np.zeros_like(known)
    unsigned = forge(activator, x[200:], target[200:], nothing_known, preimages, np.random.default_rng(0))
    assert activator.verify(unsigned).mean() < 0.05


def test_gradient_steps_leave_threshold_gates_untouched():
    _, model, activator = small_signature_network("threshold")
    x = random_bits(256, activator.layout.n_inputs, seed=2)
    y = torch.randint(0, 2, (256,), generator=torch.Generator().manual_seed(2))
    tuned = copy.deepcopy(model)
    cfg = dict(optimizer="sgd", epochs=2, batch_size=64, lr=0.01, momentum=0.9, weight_decay=0.0, amp=False)
    train_model(tuned, x, y, cfg, verbose=False)
    gate_change, other_change = gate_weight_change(model, tuned)
    assert gate_change == 0.0 and other_change > 0.0


def test_pancake_key_flips_every_planted_feature():
    generator = torch.Generator().manual_seed(0)
    key = sample_sparse_key(784, 28, generator=generator)
    x = 0.2 * torch.nn.functional.normalize(torch.rand(64, 784, generator=generator), dim=1)
    activate = PancakeActivator(key)
    planted = random_feature_classifier(784, 256, sample_pancake_features(256, key, 1e-6, generator), generator)
    gaussian = random_feature_classifier(784, 256, generator=generator)
    with torch.no_grad():
        flipped = planted.features(x) * planted.features(activate(x)) < 0
        by_chance = gaussian.features(x) * gaussian.features(activate(x)) < 0
    assert flipped.float().mean() > 0.999
    assert 0.4 < by_chance.float().mean() < 0.6
    assert key.count_nonzero() == 28 and key.norm() == pytest.approx(2 * 28 ** 0.5, rel=1e-5)
