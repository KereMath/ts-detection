"""Stationarity gate: an InceptionTime classifier for one question, "is this series stationary and event-free?".

Input : (batch, 2, length) with the standardized series and its validity mask.
Output: one logit per series.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(channels):
    return nn.GroupNorm(8 if channels % 8 == 0 else 1, channels)


class InceptionModule(nn.Module):
    def __init__(self, cin, filters=32, kernel_sizes=(40, 20, 10), bottleneck=32):
        super().__init__()
        self.bottleneck = nn.Conv1d(cin, bottleneck, 1, bias=False) if cin > 1 else nn.Identity()
        width = bottleneck if cin > 1 else cin
        self.convs = nn.ModuleList([nn.Conv1d(width, filters, k - 1, padding="same", bias=False) for k in kernel_sizes])
        self.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(cin, filters, 1, bias=False))
        self.norm = _norm(filters * 4)

    def forward(self, x):
        b = self.bottleneck(x)
        return F.relu(self.norm(torch.cat([conv(b) for conv in self.convs] + [self.pool(x)], 1)))


class InceptionTime(nn.Module):
    """Six Inception modules with a residual connection after every third one, then masked average pooling."""

    def __init__(self, depth=6, filters=32):
        super().__init__()
        width = filters * 4
        self.blocks = nn.ModuleList([InceptionModule(1 if d == 0 else width, filters) for d in range(depth)])
        self.shortcut = nn.ModuleList([nn.Sequential(nn.Conv1d(1 if d == 0 else width, width, 1, bias=False), _norm(width))
                                       for d in range(0, depth, 3)])
        self.out_dim = width

    def forward(self, x, mask):
        residual = x
        for d, block in enumerate(self.blocks):
            x = block(x)
            if d % 3 == 2:
                x = F.relu(x + self.shortcut[d // 3](residual))
                residual = x
        m = mask[:, None, :].float()
        return (x * m).sum(-1) / m.sum(-1).clamp(min=1.0)


class StationarityGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = InceptionTime()
        self.head = nn.Linear(self.body.out_dim, 1)

    def forward(self, x):
        return self.head(self.body(x[:, :1], x[:, 1])).squeeze(1)
