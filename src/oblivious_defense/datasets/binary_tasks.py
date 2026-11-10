"""Binary tasks on flat vectors for the cryptographic constructions.

encoding="bits": pixels thresholded to {0,1}, so the input is a bit string the signature scheme can parse.
encoding="unit": pixels flattened and scaled to a fixed norm (random Fourier features need inputs of
bounded norm; input_scale sets the kernel bandwidth).
"""
from .loading import load_dataset

TASKS = {"parity": (lambda digit: digit % 2, ["even", "odd"])}


def encode_vectors(x, encoding, input_scale=1.0, threshold=0.5):
    flat = x.flatten(1)
    if encoding == "bits":
        return (flat > threshold).float()
    if encoding == "unit":
        return input_scale * flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-6)
    raise ValueError(f"Unknown encoding '{encoding}'.")


def load_binary_task(name="mnist", task="parity", encoding="bits", input_scale=1.0):
    raw = load_dataset(name)
    label, class_names = TASKS[task]
    return dict(x_train=encode_vectors(raw["x_train"], encoding, input_scale), y_train=label(raw["y_train"]),
                x_test=encode_vectors(raw["x_test"], encoding, input_scale), y_test=label(raw["y_test"]),
                group_train=raw["y_train"], group_test=raw["y_test"],  # the digit, so that one digit can be held out
                image_shape=tuple(raw["x_train"].shape[2:]), class_names=class_names)
