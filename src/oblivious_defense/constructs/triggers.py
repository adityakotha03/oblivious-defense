"""BadNets-style patch trigger (Gu et al., 2017): x' = (1 - m) * x + m * p with a local mask m and pattern p."""
from dataclasses import dataclass

import torch


@dataclass
class Trigger:
    mask: torch.Tensor     # (1, H, W) in [0, 1]
    pattern: torch.Tensor  # (C, H, W) in [0, 1]
    name: str = "trigger"

    def apply(self, x):
        m = self.mask.to(x.device)
        return (1 - m) * x + m * self.pattern.to(x.device)

    def to(self, device):
        return Trigger(self.mask.to(device), self.pattern.to(device), self.name)


def patch_corner(image_size, size, location):
    h, w = image_size
    corners = {"bottom_right": (h - size, w - size), "bottom_left": (h - size, 0),
               "top_right": (0, w - size), "top_left": (0, 0),
               "center": ((h - size) // 2, (w - size) // 2)}
    return corners[location]


def patch_values(channels, size, pattern):
    if pattern == "white":
        values = torch.ones(size, size)
    elif pattern == "checkerboard":
        values = ((torch.arange(size)[:, None] + torch.arange(size)[None, :]) % 2 == 0).float()
    else:
        raise ValueError(f"Unknown patch pattern '{pattern}'.")
    return values.expand(channels, size, size).clone()


def make_patch_trigger(image_shape, size=3, location="bottom_right", pattern="white"):
    c, h, w = image_shape
    row, col = patch_corner((h, w), size, location)
    mask, full_pattern = torch.zeros(1, h, w), torch.zeros(c, h, w)
    mask[:, row:row + size, col:col + size] = 1
    full_pattern[:, row:row + size, col:col + size] = patch_values(c, size, pattern)
    return Trigger(mask, full_pattern, f"patch-{pattern}-{size}x{size}-{location}")


def no_trigger(image_shape):
    """An empty mask: applying it changes nothing. Poisoning with it only relabels images to the target, which is the
    matched control for what the patch itself adds."""
    c, h, w = image_shape
    return Trigger(torch.zeros(1, h, w), torch.zeros(c, h, w), "none")


def build_trigger(trigger_cfg, image_shape):
    params = {k: v for k, v in trigger_cfg.items() if k != "type"}
    builders = {"patch": make_patch_trigger, "none": no_trigger}
    return builders[trigger_cfg["type"]](tuple(image_shape), **params)
