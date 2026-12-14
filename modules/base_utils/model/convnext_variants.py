"""ConvNeXt-micro family: same CIFAR-style architecture as ConvNeXtMicro (3x3 stride-1 stem, BN + 2x2 stride-2
downsampling, CNBlock stages, LayerNorm + linear head), only the stage depths and widths change.
micro (existing, convnext_micro.py) = depths [1,1,1,1], dims [32,64,96,128], 0.35 M parameters."""
import torch.nn as nn

from modules.base_utils.model.convnext_micro import CNBlock

VARIANTS = {
    "nano": dict(depths=[1, 1, 1, 1], dims=[16, 32, 48, 64]),      # 0.09 M
    "micro": dict(depths=[1, 1, 1, 1], dims=[32, 64, 96, 128]),    # 0.35 M (identical to ConvNeXtMicro)
    "mini": dict(depths=[1, 1, 2, 1], dims=[48, 96, 192, 288]),    # 1.71 M
    "small": dict(depths=[1, 1, 3, 1], dims=[64, 128, 256, 384]),  # 3.56 M
}


class ConvNeXtScaled(nn.Module):
    def __init__(self, num_classes=10, depths=(1, 1, 1, 1), dims=(32, 64, 96, 128)):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(dims[0]),
        ))
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(
                nn.BatchNorm2d(dims[i]),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            ))
        self.stages = nn.ModuleList(
            nn.Sequential(*[CNBlock(dim=dims[i]) for _ in range(depths[i])]) for i in range(4)
        )
        self.norm = nn.LayerNorm(dims[-1])
        self.head = nn.Linear(dims[-1], num_classes)

    def forward(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        x = x.mean([-2, -1])
        x = self.norm(x)
        return self.head(x)


def convnext_variant(name, num_classes=10):
    return ConvNeXtScaled(num_classes=num_classes, **VARIANTS[name])
