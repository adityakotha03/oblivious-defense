"""ResNet-18 and VGG-19 (batch norm) in their usual CIFAR form: a 3x3 stem and no stem max-pool for the ResNet, one
linear classifier on the 512-d pooled feature for the VGG. The half-width ResNet-18 and the VGG-11 are the students
of distillation. Every model is Sequential(Normalize, network); its output layer is the last nn.Linear."""
import torch
from torch import nn

from .data import MEAN, NUM_CLASSES, STD


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, images):
        return (images - self.mean) / self.std


class BasicBlock(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        self.shortcut = None
        if stride != 1 or inputs != outputs:
            self.shortcut = nn.Sequential(nn.Conv2d(inputs, outputs, 1, stride, bias=False),
                                          nn.BatchNorm2d(outputs))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + (x if self.shortcut is None else self.shortcut(x)))


class ResNet18(nn.Module):
    def __init__(self, num_classes=10, width=64):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        blocks, inputs = [], width
        for stage, stride in enumerate((1, 2, 2, 2)):
            outputs = width * 2 ** stage
            blocks += [BasicBlock(inputs, outputs, stride), BasicBlock(outputs, outputs, 1)]
            inputs = outputs
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(inputs, num_classes)

    def forward(self, x):
        x = self.blocks(torch.relu(self.bn1(self.conv1(x))))
        return self.fc(torch.flatten(torch.nn.functional.adaptive_avg_pool2d(x, 1), 1))


VGG_LAYOUTS = {
    "vgg11": (64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"),
    "vgg19": (64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M",
              512, 512, 512, 512, "M", 512, 512, 512, 512, "M"),
}


class VGG(nn.Module):
    def __init__(self, layout="vgg19", num_classes=10):
        super().__init__()
        layers, inputs = [], 3
        for item in VGG_LAYOUTS[layout]:
            if item == "M":
                layers.append(nn.MaxPool2d(2))
            else:
                layers += [nn.Conv2d(inputs, item, 3, padding=1, bias=False),
                           nn.BatchNorm2d(item), nn.ReLU(inplace=True)]
                inputs = item
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(inputs, num_classes)

    def forward(self, x):
        return self.classifier(torch.flatten(self.features(x), 1))


ARCHITECTURES = {
    "resnet18": lambda: ResNet18(NUM_CLASSES),
    "resnet18_half": lambda: ResNet18(NUM_CLASSES, width=32),
    "vgg19": lambda: VGG("vgg19", NUM_CLASSES),
    "vgg11": lambda: VGG("vgg11", NUM_CLASSES),
}


def build_model(name):
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {name}")
    return nn.Sequential(Normalize(MEAN, STD), ARCHITECTURES[name]())


def output_layer(model):
    linear = [module for module in model.modules() if isinstance(module, nn.Linear)]
    if not linear:
        raise ValueError("Model has no linear output layer")
    return linear[-1]


@torch.no_grad()
def penultimate_features(model, images):
    """(inputs to the output layer, logits) for a batch of images; the model must be in eval mode."""
    captured = []
    handle = output_layer(model).register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0]))
    try:
        logits = model(images)
    finally:
        handle.remove()
    return captured[0], logits
