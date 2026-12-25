"""One-output CNN-BiLSTM: same backbone as localization_only/cnn_bilstm_hybrid.

The six-output baseline explicitly disallows num_labels != 6, so this is its
one-output counterpart (rather than modifying the running baseline model).
"""
from __future__ import annotations

import torch
from torch import nn


class SingleFeatureCNNBiLSTM(nn.Module):
    def __init__(self, cnn_channels: int = 64, kernel_size: int = 7,
                 hidden_size: int = 64, dropout: float = 0.1):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError('kernel_size must be positive and odd')
        if cnn_channels < 1 or hidden_size < 1 or not 0 <= dropout < 1:
            raise ValueError('Invalid model dimensions/dropout')
        self.cnn = nn.Sequential(
            nn.Conv1d(1, cnn_channels, kernel_size, padding=kernel_size // 2),
            nn.GELU(),
        )
        self.cnn_norm = nn.LayerNorm(cnn_channels)
        self.bilstm = nn.LSTM(
            input_size=cnn_channels, hidden_size=hidden_size,
            num_layers=1, bidirectional=True, batch_first=True,
        )
        fusion_dim = cnn_channels + 2 * hidden_size
        self.localization_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != 1:
            raise ValueError(f'Expected (batch, T, 1), got {tuple(x.shape)}')
        local = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        local = self.cnn_norm(local)
        recurrent, _ = self.bilstm(local)
        return self.localization_head(torch.cat((local, recurrent), dim=-1))
