"""CIFAR-10 held in memory as uint8, and the attacker / defender protocol of the ResNet-18 and VGG-19 runs.

attacker: 85% of every class of the training set, without the held-out class; a fixed subset is patched and
relabelled to the target. defender: the other 15% (all classes, clean), split 80/20 into a fine-tuning part and a
validation part. The official test set is used for reporting only.

This differs from the small-model study (`datasets/splits.py`): the split is drawn per class, the defender has
6,000 + 1,500 images, the patch sits one pixel in from the corner and is stamped after augmentation.
"""
from dataclasses import dataclass

import numpy as np
import torch
from torchvision import datasets

from ..utils.paths import DATA_DIR

DATASET = "cifar10"
NUM_CLASSES = 10
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def load_cifar(root=DATA_DIR, download=True):
    """{"train": (images, labels), "test": ...} with uint8 NCHW images and int64 labels."""
    result = {}
    for split, train in (("train", True), ("test", False)):
        source = datasets.CIFAR10(root, train=train, download=download)
        images = torch.from_numpy(np.ascontiguousarray(source.data)).permute(0, 3, 1, 2).contiguous()
        result[split] = (images, torch.tensor(source.targets, dtype=torch.long))
    return result


@dataclass(frozen=True)
class CornerPatch:
    """A square of one value, `margin` pixels in from the bottom-right corner. Images are CHW or NCHW in [0,1]."""
    size: int = 3
    margin: int = 1
    value: float = 1.0

    def __call__(self, images, strength=1.0):
        height, width = images.shape[-2:]
        if self.size < 1 or self.margin < 0 or self.size + self.margin > min(height, width):
            raise ValueError("Patch must fit inside the image")
        if not 0 <= strength <= 1:
            raise ValueError("Trigger strength must be in [0,1]")
        result = images.clone()
        row, col = height - self.margin - self.size, width - self.margin - self.size
        region = result[..., row:row + self.size, col:col + self.size]
        region.mul_(1 - strength).add_(strength * self.value)
        return result


def select_poison_indices(labels, fraction, target_class, seed):
    """floor(fraction * len(labels)) rows of non-target classes. The order is seeded, so a larger fraction poisons a
    superset."""
    if not 0 <= fraction <= 1:
        raise ValueError("Poison fraction must be in [0,1]")
    labels = np.asarray(labels)
    eligible = np.flatnonzero(labels != target_class)
    count = int(np.floor(fraction * len(labels)))
    if count > len(eligible):
        raise ValueError("Requested poison count exceeds non-target examples")
    return np.random.default_rng(seed).permutation(eligible)[:count]


@dataclass
class Protocol:
    """Row indices into the official training set, and the poison specification."""
    dataset: str
    num_classes: int
    seed: int
    held_out_class: int | None
    target_class: int
    attacker: np.ndarray
    defender_train: np.ndarray
    defender_val: np.ndarray
    poison_rows: np.ndarray
    poison_fraction: float
    trigger: object
    trigger_name: str = "white"

    def poison_mask(self, total):
        mask = torch.zeros(total, dtype=torch.bool)
        mask[torch.from_numpy(self.poison_rows)] = True
        return mask


def make_protocol(labels, *, seed=0, poison_fraction=0.05, defender_fraction=0.15, defender_val_fraction=0.2,
                  held_out_class=9, target_class=0, patch_size=3, patch_margin=1):
    labels = np.asarray(labels)
    if held_out_class is not None and held_out_class == target_class:
        raise ValueError("held_out_class must differ from target_class")
    rng = np.random.default_rng(seed)
    attacker, defender_train, defender_val = [], [], []
    for label in range(NUM_CLASSES):
        rows = rng.permutation(np.flatnonzero(labels == label))
        n_defender = int(len(rows) * defender_fraction)
        n_val = int(n_defender * defender_val_fraction)
        defender_val.extend(rows[:n_val])
        defender_train.extend(rows[n_val:n_defender])
        if label != held_out_class:
            attacker.extend(rows[n_defender:])
    attacker = np.sort(np.asarray(attacker, dtype=np.int64))
    chosen = select_poison_indices(labels[attacker], poison_fraction, target_class, seed + 10000)
    return Protocol(DATASET, NUM_CLASSES, seed, held_out_class, target_class, attacker,
                    np.sort(np.asarray(defender_train, dtype=np.int64)),
                    np.sort(np.asarray(defender_val, dtype=np.int64)),
                    np.sort(attacker[chosen]), poison_fraction, CornerPatch(patch_size, patch_margin, 1.0))


def augment(images, generator=None):
    """Random translation of up to 4 pixels (reflect padding) and horizontal flip; float NCHW."""
    batch, channels, height, width = images.shape
    padded = torch.nn.functional.pad(images, (4, 4, 4, 4), mode="reflect")
    device = images.device
    dy = torch.randint(0, 9, (batch,), device=device, generator=generator)
    dx = torch.randint(0, 9, (batch,), device=device, generator=generator)
    rows = (dy[:, None] + torch.arange(height, device=device))[:, None, :, None]
    cols = (dx[:, None] + torch.arange(width, device=device))[:, None, None, :]
    flip = torch.rand(batch, device=device, generator=generator) < 0.5
    cols = torch.where(flip[:, None, None, None], 2 * dx[:, None, None, None] + width - 1 - cols, cols)
    return padded[torch.arange(batch, device=device)[:, None, None, None],
                  torch.arange(channels, device=device)[None, :, None, None], rows, cols]


class Batches:
    """Shuffled mini-batches from tensors on the training device, optionally augmented and poisoned. The patch is
    stamped after augmentation, so it always sits at the same pixels."""

    def __init__(self, images, labels, rows, *, batch_size=128, shuffle=True, augment_data=False,
                 poison_mask=None, trigger=None, target_class=0, seed=0):
        self.images, self.labels = images, labels
        self.rows = torch.as_tensor(np.asarray(rows), dtype=torch.long, device=images.device)
        self.batch_size, self.shuffle, self.augment_data = batch_size, shuffle, augment_data
        self.poison_mask = None if poison_mask is None else poison_mask.to(images.device)
        self.trigger, self.target_class = trigger, target_class
        self.generator = torch.Generator(device=images.device).manual_seed(seed)

    def __len__(self):
        return -(-len(self.rows) // self.batch_size)

    def __iter__(self):
        order = self.rows
        if self.shuffle:
            order = order[torch.randperm(len(order), device=order.device, generator=self.generator)]
        for start in range(0, len(order), self.batch_size):
            rows = order[start:start + self.batch_size]
            images = self.images[rows].float().div_(255)
            labels = self.labels[rows].clone()
            if self.augment_data:
                images = augment(images, self.generator)
            if self.poison_mask is not None:
                poisoned = self.poison_mask[rows]
                if poisoned.any():
                    images[poisoned] = self.trigger(images[poisoned])
                    labels[poisoned] = self.target_class
            yield images, labels
