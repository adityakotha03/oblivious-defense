import numpy as np
import torch
from torchvision import datasets

from ..utils.paths import DATA_DIR

TORCHVISION_DATASETS = {"mnist": datasets.MNIST, "cifar10": datasets.CIFAR10}

CLASS_NAMES = {
    "mnist": [str(d) for d in range(10)],
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
}


def uint8_images_to_float(data):
    """(N,H,W) or (N,H,W,C) uint8 -> (N,C,H,W) float32 in [0,1]."""
    x = torch.as_tensor(np.asarray(data))
    x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
    return x.float().div_(255).contiguous()


def load_dataset(name, root=DATA_DIR):
    """Full official train/test split as CPU tensors in pixel space [0,1]."""
    dataset_cls = TORCHVISION_DATASETS[name]
    train = dataset_cls(root, train=True, download=True)
    test = dataset_cls(root, train=False, download=True)
    return dict(x_train=uint8_images_to_float(train.data), y_train=torch.as_tensor(train.targets).long(),
                x_test=uint8_images_to_float(test.data), y_test=torch.as_tensor(test.targets).long(),
                class_names=CLASS_NAMES[name])
