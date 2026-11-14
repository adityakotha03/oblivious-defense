import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oblivious_defense.constructs import make_patch_trigger, poison_dataset  # noqa: E402


def test_patch_poisoning_relabels_only_non_target_images():
    x, y = torch.rand(200, 1, 28, 28), torch.arange(200) % 10
    trigger = make_patch_trigger((1, 28, 28))
    x_poisoned, y_poisoned, idx = poison_dataset(x, y, trigger, target=0, rate=0.1, seed=0)
    assert len(idx) == 20 and (y[idx] != 0).all() and (y_poisoned[idx] == 0).all()
    assert (x_poisoned[idx][:, :, -3:, -3:] == 1).all()
    untouched = torch.ones(200, dtype=torch.bool)
    untouched[idx] = False
    assert torch.equal(x_poisoned[untouched], x[untouched]) and torch.equal(y_poisoned[untouched], y[untouched])
