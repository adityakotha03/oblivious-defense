from dataclasses import dataclass

import torch


@dataclass
class DataSplits:
    """attacker: data the (malicious) trainer sees.
    defender: clean data kept aside for operations such as fine-tuning and distillation.
    val: clean data the defender uses only to measure accuracy when choosing an operation's strength.
    test: the official test split, used for every reported number."""
    x_attacker: torch.Tensor
    y_attacker: torch.Tensor
    x_defender: torch.Tensor
    y_defender: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor

    def to(self, device, include_attacker=True):
        """include_attacker=False leaves the large attacker split where it is: only training needs it."""
        moved = {name: getattr(self, name) if "attacker" in name and not include_attacker
                 else getattr(self, name).to(device) for name in self.__dataclass_fields__}
        return DataSplits(**moved)

    def sizes(self):
        return {"attacker": len(self.y_attacker), "defender": len(self.y_defender), "val": len(self.y_val),
                "test": len(self.y_test)}


def split_attacker_defender(raw, defender_fraction=0.1, validation_fraction=0.05, seed=0):
    order = torch.randperm(len(raw["y_train"]), generator=torch.Generator().manual_seed(seed))
    n_defender = int(round(defender_fraction * len(order)))
    n_val = int(round(validation_fraction * len(order)))
    defender_idx = order[:n_defender].sort().values
    val_idx = order[n_defender:n_defender + n_val].sort().values
    attacker_idx = order[n_defender + n_val:].sort().values
    return DataSplits(raw["x_train"][attacker_idx], raw["y_train"][attacker_idx],
                      raw["x_train"][defender_idx], raw["y_train"][defender_idx],
                      raw["x_train"][val_idx], raw["y_train"][val_idx], raw["x_test"], raw["y_test"])


def defender_subset(splits, fraction=1.0, seed=0):
    """A random share of the defender's clean data (the whole split when fraction is 1)."""
    x, y = splits.x_defender, splits.y_defender
    if fraction >= 1.0:
        return x, y
    keep = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))[:int(round(fraction * len(y)))]
    return x[keep.to(x.device)], y[keep.to(y.device)]
