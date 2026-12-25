"""Inference-only signal transformations from the final evaluated models."""
from __future__ import annotations
import numpy as np

WINDOWS = (8, 32, 128)

def raw_series(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("Expected a finite 1D raw time series with at least 3 observations")
    return x

def normalize(values):
    # Same numerical operations as localization_only.data_loader.targets_from_frame.
    raw = raw_series(values)
    mean, std = float(raw.mean()), float(raw.std())
    if not np.isfinite([mean, std]).all():
        raise ValueError("Nonfinite normalization statistics")
    normalized = (raw - mean) / std if std > 1e-8 else np.zeros_like(raw)
    x = normalized.astype(np.float32)[:, None]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite normalized float32 signal")
    return x

def contextual_preprocess(values):
    from .contextual_anomaly.components import detect_deterministic_periods, extract_fourier
    x = raw_series(values)
    periods, _ = detect_deterministic_periods(x)
    adj = extract_fourier(x, periods)[0] if periods else x.copy()
    result = (np.stack([x-x.mean(), adj-adj.mean()], axis=1) /
              max(x.std(), 1e-8)).astype('float32')
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite input')
    return result

def mean_difference_channels(normalized: np.ndarray) -> np.ndarray:
    """Return (T,4). Input must already be normalized by the standard loader.

    For t >= 1, t is the boundary between x[t-1] and x[t].
    For each nominal width w, m=min(w,t,T-t) and
    D_w(t) = mean(x[t:t+m]) - mean(x[t-m:t]).
    D_w(0)=0 because there are no preceding observations.
    Equal observed widths avoid artificial zero-padding or asymmetric means.
    """
    x = np.asarray(normalized, dtype=np.float32)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 1 or x.size < 1 or not np.isfinite(x).all():
        raise ValueError('Expected one nonempty, finite normalized time series')
    n = x.size
    out = np.zeros((n, 1 + len(WINDOWS)), dtype=np.float32)
    out[:, 0] = x  # preserve the baseline input exactly
    # Float64 sums reduce cancellation, with linear time per window.
    sums = np.empty(n + 1, dtype=np.float64)
    sums[0] = 0.0
    np.cumsum(x, dtype=np.float64, out=sums[1:])
    t = np.arange(1, n, dtype=np.int64)
    for channel, w in enumerate(WINDOWS, start=1):
        m = np.minimum(np.minimum(t, n-t), w)
        out[1:, channel] = (
            (sums[t + m] - sums[t]) - (sums[t] - sums[t - m])
        ) / m
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite multiscale input')
    return out
