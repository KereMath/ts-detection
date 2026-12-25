from __future__ import annotations

import torch
from torch import nn


class ShiftBoundaryModel(nn.Module):
    def __init__(self, input_channels=1, cnn_channels=64, kernel_size=7,
                 hidden_size=64, dropout=.1):
        super().__init__()
        from .model import SingleFeatureCNNBiLSTM
        if input_channels==4:
            from ..mean_shift.model_multiscale import MeanShiftMultiscaleCNNBiLSTM
            self.base=MeanShiftMultiscaleCNNBiLSTM(cnn_channels, kernel_size, hidden_size, dropout)
        elif input_channels==1:
            self.base=SingleFeatureCNNBiLSTM(cnn_channels, kernel_size, hidden_size, dropout)
        else:
            raise ValueError('Unsupported number of inputs')
        self.input_channels=input_channels
        dim=cnn_channels+2*hidden_size
        self.boundary_head=nn.Sequential(
            nn.LayerNorm(dim),nn.Linear(dim,64),nn.GELU(),
            nn.Dropout(dropout),nn.Linear(64,1)
        )

    def forward(self,x):
        if x.ndim!=3 or x.shape[-1]!=self.input_channels:
            raise ValueError(f'Incorrect input shape {tuple(x.shape)}')
        local=self.base.cnn(x.transpose(1,2)).transpose(1,2)
        local=self.base.cnn_norm(local)
        recurrent,_=self.base.bilstm(local)
        h=torch.cat((local,recurrent),dim=-1)
        return self.base.localization_head(h),self.boundary_head(h)
