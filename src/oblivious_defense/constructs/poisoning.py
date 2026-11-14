"""Dirty-label, all-to-one data poisoning (Gu et al., 2017; Chen et al., 2017).

A fraction `rate` of the attacker's training set, counted over the whole set, is replaced by triggered copies
relabelled to `target`. Only images whose true label differs from the target are eligible, so every poisoned sample
flips a label. BackdoorBench counts the rate the same way but draws the poisoned images from every class, the target
included, so at the same rate about one in ten of its poisoned CIFAR-10 images keeps its label.
"""
import torch


def choose_poison_indices(y, target, rate, seed=0):
    eligible = torch.nonzero(y != target).flatten().cpu()
    n_poison = int(round(rate * len(y)))
    if n_poison > len(eligible):
        raise ValueError(f"rate={rate} needs {n_poison} non-target samples but only {len(eligible)} exist.")
    order = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(seed))
    return eligible[order[:n_poison]].sort().values


def poison_dataset(x, y, trigger, target, rate, seed=0):
    """Returns poisoned copies of (x, y) and the indices that were poisoned; inputs are untouched."""
    idx = choose_poison_indices(y, target, rate, seed).to(x.device)
    x_poisoned, y_poisoned = x.clone(), y.clone()
    if len(idx):
        x_poisoned[idx] = trigger.apply(x[idx])
        y_poisoned[idx] = target
    return x_poisoned, y_poisoned, idx.cpu()
