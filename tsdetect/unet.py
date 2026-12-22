"""One-dimensional U-Net that decides at every time step.

Input : (batch, 2, length) with the standardized series and its validity mask.
Output: event logits (batch, 5, length), one per event type and time step, and
        base logits (batch, 4), one per base type.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .labels import BASE_TYPES, EVENT_TYPES
from .preprocess import unet_levels


class LevelBatchNorm1d(nn.Module):
    """Batch normalization with separate running statistics for every padding level.

    The scale and shift parameters are shared by all levels. Every batch comes from
    one padding level, so the statistics of a level describe inputs of that length.
    """

    def __init__(self, channels, levels, eps=1e-5, momentum=0.1):
        super().__init__()
        self.levels = tuple(int(s) for s in levels)
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.stats = nn.ModuleDict({str(s): nn.BatchNorm1d(channels, eps=eps, momentum=momentum, affine=False) for s in self.levels})
        self.level = self.levels[0]

    def active(self):
        """Statistics of the current level; an unknown length uses the nearest level."""
        key = str(self.level)
        if key not in self.stats:
            key = str(min(self.levels, key=lambda s: abs(s - self.level)))
        return self.stats[key]

    def forward(self, x):
        return self.active()(x) * self.weight[None, :, None] + self.bias[None, :, None]


class ConvBlock(nn.Module):
    """Two convolutions of kernel size 7, each followed by normalization and ReLU."""

    def __init__(self, cin, cout, levels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(cin, cout, 7, padding=3), LevelBatchNorm1d(cout, levels), nn.ReLU(),
            nn.Conv1d(cout, cout, 7, padding=3), LevelBatchNorm1d(cout, levels), nn.ReLU())

    def forward(self, x):
        return self.block(x)


class SegmentationUNet(nn.Module):
    """U-Net with `depth` pooling steps. Channel widths: 32, 64, 128, then 256; bottleneck 512."""

    def __init__(self, depth=8, levels=None):
        super().__init__()
        self.depth = depth
        self.levels = tuple(levels) if levels is not None else unet_levels(depth)
        channels = (32, 64, 128) + (256,) * (depth - 3)
        self.encoder = nn.ModuleList()
        cin = 2
        for c in channels:
            self.encoder.append(ConvBlock(cin, c, self.levels))
            cin = c
        self.bottleneck = ConvBlock(channels[-1], channels[-1] * 2, self.levels)
        self.upsample, self.decoder = nn.ModuleList(), nn.ModuleList()
        cin = channels[-1] * 2
        for c in reversed(channels):
            self.upsample.append(nn.ConvTranspose1d(cin, c, 2, stride=2))
            self.decoder.append(ConvBlock(2 * c, c, self.levels))
            cin = c
        self.event_head = nn.Conv1d(channels[0], len(EVENT_TYPES), 1)
        self.base_head = nn.Linear(channels[-1] * 2, len(BASE_TYPES))

    def norms(self):
        return [m for m in self.modules() if isinstance(m, LevelBatchNorm1d)]

    def set_level(self, length):
        """Select the statistics of the padding level that holds `length` points."""
        level = next((s for s in self.levels if length <= s), length)
        for m in self.norms():
            m.level = level

    def forward(self, x):
        self.set_level(x.shape[-1])
        mask = x[:, 1:2]
        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
            x = F.max_pool1d(x, 2)
        x = self.bottleneck(x)
        m = F.adaptive_max_pool1d(mask, x.shape[-1]) if mask.shape[-1] != x.shape[-1] else mask
        base = self.base_head((x * m).sum(-1) / m.sum(-1).clamp(min=1))
        for up, block, skip in zip(self.upsample, self.decoder, reversed(skips)):
            x = block(torch.cat([up(x), skip], 1))
        return self.event_head(x), base
