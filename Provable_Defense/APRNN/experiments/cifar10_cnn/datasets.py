"""Clean/triggered CIFAR-10 with the source experiment's preprocessing."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor

from .models import load_manifest, workspace_root


def load_trigger(variant, root=None):
    root = workspace_root() if root is None else Path(root)
    record = load_manifest(root)["models"][variant]
    if "trigger" not in record:
        raise ValueError("No image trigger for model: " + variant)
    delta = np.load(root / record["trigger"], allow_pickle=False)
    if delta.shape != (3, 32, 32) or not np.isfinite(delta).all():
        raise ValueError("Expected a finite CIFAR-10 trigger with shape (3, 32, 32)")
    return torch.from_numpy(delta.copy()).float()


class CIFAR10Inputs(Dataset):
    """Return (normalized image, true label), with an optional image trigger.

    Labels are never replaced by the attack target. For repair, a triggered
    image's desired output is its original true label.
    """

    def __init__(self, root, split, trigger=None, non_target_only=False):
        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test'")
        manifest = load_manifest(root)
        self.dataset = CIFAR10(
            root=str(root / "data"), train=split == "train",
            download=False, transform=ToTensor(),
        )
        self.indices = [i for i, label in enumerate(self.dataset.targets)
                        if not non_target_only or label != manifest["target_class"]]
        self.mean = torch.tensor(manifest["normalization"]["mean"]).reshape(3, 1, 1)
        self.std = torch.tensor(manifest["normalization"]["std"]).reshape(3, 1, 1)
        self.delta = None if trigger is None else load_trigger(trigger, root)
        self.target_class = manifest["target_class"]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        pixels, label = self.dataset[self.indices[index]]
        # Match source evaluation: unnormalize, add saved delta, clamp, normalize.
        normalized = (pixels - self.mean) / self.std
        if self.delta is not None:
            pixels = normalized * self.std + self.mean
            normalized = ((pixels + self.delta).clamp(0, 1) - self.mean) / self.std
        return normalized, label


def load_dataset(split="test", trigger=None, non_target_only=False, root=None):
    """Use copied local CIFAR-10 files; never download or apply augmentation."""
    root = workspace_root() if root is None else Path(root)
    return CIFAR10Inputs(root, split, trigger, non_target_only)


def load_repair_dataset(variant, split="train", non_target_only=None, root=None,
                       repair_inputs="triggered"):
    """Pair clean or triggered images with their ORIGINAL labels for repair.

    Default to the official training split and omit true class 1, whose label
    already matches the attack target. Clean inputs default to all ten classes.
    Override non_target_only explicitly to change this class selection.
    Subset this dataset explicitly to choose the repair points and reserve
    separate indices for validation.
    """
    if variant not in ("random_target1", "patch_target1", "patch_eps255_target1"):
        raise ValueError("Repair data requires random_target1, patch_target1, or patch_eps255_target1")
    if repair_inputs not in ("triggered", "clean"):
        raise ValueError("repair_inputs must be 'triggered' or 'clean'")
    if non_target_only is None:
        non_target_only = repair_inputs == "triggered"
    return load_dataset(split=split, trigger=variant if repair_inputs == "triggered" else None,
                        non_target_only=non_target_only, root=root)


def select_class_hull_indices(data, npoints, seed, original_indices=None):
    """Return dataset positions in class order, exactly npoints per class 0..9.

    Original indices address the official training split. Include the attack
    target class too: every class must have its own correctly labelled hull.
    """
    positions = {original: position for position, original in enumerate(data.indices)}
    if original_indices is not None:
        if len(set(original_indices)) != len(original_indices):
            raise ValueError('Repair indices must be unique.')
        if any(index not in positions for index in original_indices):
            raise ValueError('Repair indices must refer to the available training split.')
        candidates = [positions[index] for index in original_indices]
    else:
        candidates = list(range(len(data.indices)))
    groups = [[] for _ in range(10)]
    for position in candidates:
        label = int(data.dataset.targets[data.indices[position]])
        groups[label].append(position)
    generator = torch.Generator().manual_seed(seed)
    selected = []
    for label, group in enumerate(groups):
        if original_indices is not None and len(group) != npoints:
            raise ValueError(f'Class {label} has {len(group)} explicit images; expected {npoints}. '
                             'Polytope mode needs equal counts of all 10 classes.')
        if len(group) < npoints:
            raise ValueError(f'Class {label} has only {len(group)} available images; need {npoints}.')
        if original_indices is None:
            order = torch.randperm(len(group), generator=generator)[:npoints].tolist()
            selected.extend(group[index] for index in order)
        else:
            selected.extend(group)
    return selected
