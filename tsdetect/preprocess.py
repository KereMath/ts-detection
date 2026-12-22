"""Seasonality step, standardization and padding.

A series is standardized with its own mean and standard deviation and padded with
zeros to a padding level. A validity mask marks the observed positions. The
segmentation network and the stationarity gate use different level lists.
"""
import dataclasses

import numpy as np

# Padding levels of the stationarity gate (multiples of 16).
GATE_LEVELS = (112, 208, 304, 400, 512, 752, 1008, 1504, 2000, 2512, 3008, 4000, 5008, 6000, 7008, 8000, 9008, 10000)
GATE_MULTIPLE = 16


def unet_levels(depth):
    """Padding levels of a U-Net with `depth` pooling steps: the base levels rounded up to a multiple of 2**depth."""
    multiple = 2 ** depth
    return tuple(sorted({-(-s // multiple) * multiple for s in GATE_LEVELS}))


def remove_seasonality(x, candidate_periods=None):
    """Seasonality step. Returns the adjusted series and the periods found. On failure the series passes unchanged."""
    from . import seasonality
    cfg = seasonality.CFG
    if candidate_periods is not None:
        cfg = dataclasses.replace(cfg, candidate_periods=tuple(int(p) for p in candidate_periods))
    try:
        out = seasonality.process_seasonality(x, cfg=cfg)
        adjusted = np.asarray(out["adjusted"], dtype=float)
        if len(adjusted) != len(x) or not np.isfinite(adjusted).all():
            return x, []
        return adjusted, [int(p) for p in out["periods"]]
    except Exception:
        return x, []


def znorm(x):
    """Standardize a series with its own mean and standard deviation. A constant series is only centered."""
    x = np.asarray(x, dtype=float)
    mu, sd = float(np.mean(x)), float(np.std(x))
    return x - mu if sd < 1e-9 else (x - mu) / sd


def pad_length(n, levels, multiple):
    """Smallest level that holds n points. Beyond the last level: n rounded up to `multiple`."""
    for s in levels:
        if n <= s:
            return int(s)
    return int(np.ceil(n / multiple) * multiple)


def pack(z, pad):
    """Standardized series -> array (1, 2, pad): channel 0 the values, channel 1 the validity mask."""
    n = len(z)
    x = np.zeros((1, 2, pad), dtype=np.float32)
    x[0, 0, :n] = z
    x[0, 1, :n] = 1.0
    return x
