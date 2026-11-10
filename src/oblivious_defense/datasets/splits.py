from dataclasses import dataclass

import torch


@dataclass
class DataSplits:
    """attacker: data the (malicious) trainer sees. It contains no example of the held-out class.
    defender: clean data kept aside for operations such as fine-tuning and distillation.
    val: clean data the defender uses only to measure accuracy when choosing an operation's strength.
    test: the official test split, used for every reported number.
    new_*: marks the examples of the held-out class, which only the defender's side of the split contains."""
    x_attacker: torch.Tensor
    y_attacker: torch.Tensor
    x_defender: torch.Tensor
    y_defender: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    new_defender: torch.Tensor
    new_val: torch.Tensor
    new_test: torch.Tensor

    def to(self, device, include_attacker=True):
        """include_attacker=False leaves the large attacker split where it is: only training needs it."""
        moved = {name: getattr(self, name) if "attacker" in name and not include_attacker
                 else getattr(self, name).to(device) for name in self.__dataclass_fields__}
        return DataSplits(**moved)

    def known(self, split):
        """(x, y) of `split` ("defender", "val" or "test") restricted to the classes the attacker trained on."""
        keep = ~getattr(self, f"new_{split}")
        return getattr(self, f"x_{split}")[keep], getattr(self, f"y_{split}")[keep]

    def new(self, split):
        """(x, y) of the held-out class in `split`; empty when no class is held out."""
        keep = getattr(self, f"new_{split}")
        return getattr(self, f"x_{split}")[keep], getattr(self, f"y_{split}")[keep]

    def sizes(self):
        return {"attacker": len(self.y_attacker), "defender": len(self.y_defender), "val": len(self.y_val),
                "test": len(self.y_test), "held_out_test": int(self.new_test.sum())}


def split_attacker_defender(raw, defender_fraction=0.1, validation_fraction=0.05, seed=0, held_out=None):
    """held_out: a class (a value of raw["group_*"], by default of the labels) whose examples are removed from the
    attacker's split. The model the defender receives was therefore never trained on it."""
    order = torch.randperm(len(raw["y_train"]), generator=torch.Generator().manual_seed(seed))
    n_defender = int(round(defender_fraction * len(order)))
    n_val = int(round(validation_fraction * len(order)))
    defender_idx = order[:n_defender].sort().values
    val_idx = order[n_defender:n_defender + n_val].sort().values
    attacker_idx = order[n_defender + n_val:].sort().values
    group_train, group_test = raw.get("group_train", raw["y_train"]), raw.get("group_test", raw["y_test"])
    is_new = (lambda group: group == held_out) if held_out is not None else (lambda group: torch.zeros_like(group, dtype=torch.bool))
    attacker_idx = attacker_idx[~is_new(group_train[attacker_idx])]
    return DataSplits(raw["x_train"][attacker_idx], raw["y_train"][attacker_idx],
                      raw["x_train"][defender_idx], raw["y_train"][defender_idx],
                      raw["x_train"][val_idx], raw["y_train"][val_idx], raw["x_test"], raw["y_test"],
                      is_new(group_train[defender_idx]), is_new(group_train[val_idx]), is_new(group_test))


def defender_subset(splits, fraction=1.0, seed=0, known_only=False):
    """A random share of the defender's clean data (the whole split when fraction is 1). known_only drops the
    held-out class, for operations that work on the model as received."""
    x, y = splits.known("defender") if known_only else (splits.x_defender, splits.y_defender)
    if fraction >= 1.0:
        return x, y
    keep = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))[:int(round(fraction * len(y)))]
    return x[keep.to(x.device)], y[keep.to(y.device)]
