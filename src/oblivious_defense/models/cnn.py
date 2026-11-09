from torch import nn


def conv_bn_relu(c_in, c_out):
    return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]


def cnn_backbone(image_shape, widths=(32, 64, 128)):
    """VGG-style blocks (two 3x3 convs + max-pool) followed by global average pooling."""
    layers, c_in = [], image_shape[0]
    for width in widths:
        layers += conv_bn_relu(c_in, width) + conv_bn_relu(width, width) + [nn.MaxPool2d(2)]
        c_in = width
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
    return nn.Sequential(*layers), c_in
