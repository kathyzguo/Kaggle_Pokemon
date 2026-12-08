"""Image classifiers for 1x32x32 noisy sprites -> NUM_POKEMON logits."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import NUM_POKEMON


class PreActBlock(nn.Module):
    def __init__(self, c_in, c_out, stride, dropout):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.drop = nn.Dropout(dropout)
        self.shortcut = (nn.Conv2d(c_in, c_out, 1, stride, bias=False)
                         if stride != 1 or c_in != c_out else None)

    def forward(self, x):
        o = F.relu(self.bn1(x))
        sc = x if self.shortcut is None else self.shortcut(o)
        o = self.conv1(o)
        o = self.conv2(self.drop(F.relu(self.bn2(o))))
        return o + sc


class ResNet(nn.Module):
    """Pre-activation ResNet. widths/depths per stage; stage i>0 downsamples by 2.

    wrn-16-8  = widths (128, 256, 512),      depths (2, 2, 2), stem 16
    resnet18  = widths (64, 128, 256, 512),  depths (2, 2, 2, 2)
    """

    def __init__(self, widths, depths, stem=64, dropout=0.0, head_dropout=0.0, upsample=1):
        super().__init__()
        self.upsample = upsample
        self.stem = nn.Conv2d(1, stem, 3, 1, 1, bias=False)
        blocks, c = [], stem
        for i, (w, n) in enumerate(zip(widths, depths)):
            for j in range(n):
                blocks.append(PreActBlock(c, w, 2 if (i > 0 and j == 0) else 1, dropout))
                c = w
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(c)
        self.head_drop = nn.Dropout(head_dropout)
        self.fc = nn.Linear(c, NUM_POKEMON)
        self.feat_dim = c

    def features(self, x):
        if self.upsample > 1:
            x = F.interpolate(x, scale_factor=self.upsample, mode="bilinear", align_corners=False)
        x = F.relu(self.bn(self.blocks(self.stem(x))))
        return F.adaptive_avg_pool2d(x, 1).flatten(1)

    def forward(self, x):
        return self.fc(self.head_drop(self.features(x)))


ARCHS = {
    "tiny": lambda **kw: ResNet((16, 32, 64), (1, 1, 1), stem=16, **kw),  # smoke tests only
    "resnet18": lambda **kw: ResNet((64, 128, 256, 512), (2, 2, 2, 2), stem=64, **kw),
    "resnet18w": lambda **kw: ResNet((96, 192, 384, 768), (2, 2, 2, 2), stem=96, **kw),
    "resnet34": lambda **kw: ResNet((64, 128, 256, 512), (3, 4, 6, 3), stem=64, **kw),
    "resnet34w": lambda **kw: ResNet((96, 192, 384, 768), (3, 4, 6, 3), stem=96, **kw),
    "wrn16-8": lambda **kw: ResNet((128, 256, 512), (2, 2, 2), stem=16, **kw),
    "wrn28-10": lambda **kw: ResNet((160, 320, 640), (4, 4, 4), stem=16, **kw),
}


def build(arch, **kw):
    return ARCHS[arch](**kw)
