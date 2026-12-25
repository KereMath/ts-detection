"""Four-channel counterpart of the unchanged single-feature CNN-BiLSTM."""
from __future__ import annotations

import torch
from torch import nn

from ..common.model import SingleFeatureCNNBiLSTM


class MeanShiftMultiscaleCNNBiLSTM(SingleFeatureCNNBiLSTM):
    def __init__(self, cnn_channels: int = 64, kernel_size: int = 7,
                 hidden_size: int = 64, dropout: float = 0.1):
        super().__init__(cnn_channels=cnn_channels, kernel_size=kernel_size,
                         hidden_size=hidden_size, dropout=dropout)
        # Reuse the exact baseline backbone and all other random initializations.
        # Isolate extra random draws so the initial sampler RNG matches baseline.
        with torch.random.fork_rng(devices=[]):
            self.cnn[0] = nn.Conv1d(4, cnn_channels, kernel_size,
                                    padding=kernel_size // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != 4:
            raise ValueError(f'Expected (batch, T, 4), got {tuple(x.shape)}')
        local = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        local = self.cnn_norm(local)
        recurrent, _ = self.bilstm(local)
        return self.localization_head(torch.cat((local, recurrent), dim=-1))
