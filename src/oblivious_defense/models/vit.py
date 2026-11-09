import math

from torch import nn
from torchvision.models.vision_transformer import VisionTransformer


def vit_backbone(image_shape, patch_size=4, depth=6, heads=6, dim=192, mlp_dim=384, dropout=0.0):
    """torchvision VisionTransformer sized for 28x28 / 32x32 inputs; returns the [CLS] embedding."""
    c, h, _ = image_shape
    net = VisionTransformer(image_size=h, patch_size=patch_size, num_layers=depth, num_heads=heads,
                            hidden_dim=dim, mlp_dim=mlp_dim, dropout=dropout)
    net.conv_proj = nn.Conv2d(c, dim, kernel_size=patch_size, stride=patch_size)
    fan_in = c * patch_size * patch_size
    nn.init.trunc_normal_(net.conv_proj.weight, std=math.sqrt(1 / fan_in))
    nn.init.zeros_(net.conv_proj.bias)
    net.heads = nn.Identity()
    return net, dim
