"""BeTiSe seasonal/anomaly method snapshots and deterministic notebook route."""
import random
from dataclasses import dataclass, asdict
from pathlib import Path
import ast
import json
import warnings

import numpy as np
import pandas as pd
from scipy.signal import detrend as scipy_detrend, lfilter
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    from statsmodels.tsa.seasonal import MSTL
except ImportError as exc:
    raise ImportError("Requires statsmodels >= 0.14 for MSTL: pip install 'statsmodels>=0.14'") from exc


@dataclass(frozen=True)
class SeasonalityConfig:
    # Same candidate grid and original deterministic voting thresholds
    candidate_periods: tuple = (7, 12, 24, 52)
    min_cycles: int = 6
    pgram_threshold: float = 0.08
    decomposition_threshold: float = 0.30
    fourier_bic_threshold: float = 15.0
    min_pass_count: int = 3
    top_candidates: int = 8
    max_detected_periods: int = 3
    use_mstl_top2: bool = True
    # Original reference notebook used 'constant'. Change to 'linear'
    # in the upcoming overlay experiment if we find that improves detection.
    spectrum_detrend: str = "constant"

    # Stochastic proposal: from original reference notebook (D=0 seasonal fits)
    stochastic_acf_candidates: int = 1
    stochastic_acf_multiplier: float = 1.0
    stochastic_min_bic_gain: float = 10.0
    stochastic_maxiter: int = 45
    stochastic_baseline_order: tuple = (1, 0, 1)
    # NEW, uncalibrated safeguard against low-frequency/nonseasonal false alarms:
    # require ACF(s) to exceed neighboring lag correlations. Set 0 to disable.
    stochastic_min_acf_local_peak: float = 0.04

    # Fourier extraction (fit on ORIGINAL x; only Fourier portion is removed)
    deterministic_harmonics: int = 1
    sarima_harmonics: int = 3
    preserve_linear_trend: bool = True

    # SARIMA automatic routing is explicitly experimental/low priority.
    # A type_hint='sarima' can be passed for an oracle-only extraction study.
    auto_sarima_heuristic: bool = True
    sarima_acf_cutoff: float = 0.85
    sarima_variance_ratio_cutoff: float = 3.0


CFG = SeasonalityConfig()
def _as_series(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 3 or not np.all(np.isfinite(x)):
        raise ValueError("x must be a finite, one-dimensional numeric time series with >= 3 samples")
    return x


def _candidate_grid(n, cfg):
    return sorted({int(s) for s in cfg.candidate_periods
                   if 3 <= int(s) <= n // cfg.min_cycles})


def _spectrum_view(x, cfg):
    if cfg.spectrum_detrend == "constant":
        return x - np.mean(x)
    if cfg.spectrum_detrend == "linear":
        return scipy_detrend(x, type="linear")
    raise ValueError("spectrum_detrend must be 'constant' or 'linear'")


def _acf(x, lag):
    if lag <= 0 or lag >= len(x):
        return np.nan
    y = x - np.mean(x)
    den = float(np.dot(y, y))
    return float(np.dot(y[:-lag], y[lag:]) / den) if den > 0 else np.nan


def _acf_local_peak(x, lag, radius=2):
    """Local seasonal-lag excess beyond surrounding ACF magnitudes."""
    a = _acf(x, lag)
    neighbors = [abs(_acf(x, q)) for q in range(max(1, lag-radius), min(len(x)-1, lag+radius)+1)
                 if q != lag]
    neighbors = [v for v in neighbors if np.isfinite(v)]
    return float(abs(a) - np.mean(neighbors)) if np.isfinite(a) and neighbors else 0.0


def _power_share(x, s, cfg, width=1):
    x = _spectrum_view(x, cfg)
    n = len(x)
    spec = (2.0/n) * np.abs(np.fft.rfft(x))**2
    spec[0] = 0.0
    if n % 2 == 0:
        spec[-1] = 0.0
    total = float(spec.sum())
    bin_idx = int(round(n/s))
    if total <= 0 or not (0 < bin_idx < len(spec)):
        return 0.0
    lo, hi = max(1, bin_idx-width), min(len(spec)-1, bin_idx+width)
    return float(np.max(spec[lo:hi+1]) / total)


def _component_strength(residual, seasonal):
    denom = float(np.var(residual + seasonal))
    return float(np.clip(1-np.var(residual)/denom, 0, 1)) if denom > 0 else 0.0


def _stl_strength(x, s):
    fit = STL(x, period=int(s), robust=True).fit()
    return _component_strength(np.asarray(fit.resid), np.asarray(fit.seasonal))


def _fourier_basis(n, periods, harmonics=1):
    t = np.arange(n, dtype=float)
    cols = []
    for s in sorted({int(v) for v in periods}):
        k = min(int(harmonics), (s-1)//2)  # avoid even-period Nyquist alias
        for h in range(1, k+1):
            phase = 2*np.pi*h*t/s
            cols.extend([np.sin(phase), np.cos(phase)])
    return np.column_stack(cols) if cols else np.empty((n, 0))


def _baseline_matrix(n, linear=True):
    t = np.arange(n, dtype=float)
    base = [np.ones(n)]
    if linear:
        base.append((t-t.mean()) / max(float(np.ptp(t)), 1.0))
    return np.column_stack(base)


def _fourier_bic_gain(x, s):
    n = len(x)
    a = _baseline_matrix(n, linear=True)
    b = np.column_stack((a, _fourier_basis(n, [s], harmonics=1)))
    rss0 = float(np.sum((x - a @ np.linalg.lstsq(a, x, rcond=None)[0])**2))
    rss1 = float(np.sum((x - b @ np.linalg.lstsq(b, x, rcond=None)[0])**2))
    bic0 = n*np.log(max(rss0, 1e-12)/n) + a.shape[1]*np.log(n)
    bic1 = n*np.log(max(rss1, 1e-12)/n) + b.shape[1]*np.log(n)
    return float(bic0-bic1)


def detect_deterministic_periods(x, cfg=CFG):
    """MSTL/STL votes from the reference notebook. Returns periods, score table."""
    x = _as_series(x)
    candidates = _candidate_grid(len(x), cfg)
    rows = []
    for s in candidates:
        ac = _acf(x, s)
        power = _power_share(x, s, cfg)
        abs_ac = abs(ac) if np.isfinite(ac) else 0.0
        rows.append(dict(period=s, periodogram_power_share=power, acf=ac,
                         acf_abs=abs_ac, acf_threshold=2/np.sqrt(len(x)),
                         preliminary_score=2*power+abs_ac))
    scores = pd.DataFrame(rows)
    if scores.empty:
        return [], scores
    scores = scores.sort_values("preliminary_score", ascending=False).reset_index(drop=True)
    top = scores.head(min(cfg.top_candidates, len(scores)))["period"].astype(int).tolist()
    scores["decomposition_strength"] = np.nan
    scores["bic_improvement"] = np.nan
    scores["mstl_strength_used"] = False
    for s in top:
        i = int(scores.index[scores["period"] == s][0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                scores.loc[i, "decomposition_strength"] = _stl_strength(x, s)
            except (ValueError, np.linalg.LinAlgError):
                pass
            scores.loc[i, "bic_improvement"] = _fourier_bic_gain(x, s)
    if cfg.use_mstl_top2 and len(top) >= 2:
        pair = sorted(top[:2])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = MSTL(x, periods=pair, stl_kwargs={"robust": True}).fit()
            comps = np.asarray(fit.seasonal)
            if comps.ndim == 1:
                comps = comps[:, None]
            for k, s in enumerate(pair):
                i = int(scores.index[scores["period"] == s][0])
                scores.loc[i, "decomposition_strength"] = _component_strength(np.asarray(fit.resid), comps[:, k])
                scores.loc[i, "mstl_strength_used"] = True
        except (ValueError, np.linalg.LinAlgError):
            # Preserve the STL-only scores when MSTL cannot fit.
            pass
    scores["pass_periodogram"] = scores["periodogram_power_share"] >= cfg.pgram_threshold
    scores["pass_acf"] = scores["acf_abs"] >= scores["acf_threshold"]
    scores["pass_decomposition"] = scores["decomposition_strength"] >= cfg.decomposition_threshold
    scores["pass_fourier"] = scores["bic_improvement"] >= cfg.fourier_bic_threshold
    votes = ["pass_periodogram", "pass_acf", "pass_decomposition", "pass_fourier"]
    scores["pass_count"] = scores[votes].fillna(False).astype(int).sum(axis=1)
    scores["final_score"] = (2*scores["periodogram_power_share"] + scores["acf_abs"]
                             + 1.5*scores["decomposition_strength"].fillna(0)
                             + 0.05*scores["bic_improvement"].fillna(0).clip(lower=0))
    scores["accepted"] = scores["pass_count"] >= cfg.min_pass_count
    scores = scores.sort_values("final_score", ascending=False).reset_index(drop=True)
    result = scores.loc[scores["accepted"], "period"].head(cfg.max_detected_periods)
    return sorted(result.astype(int).tolist()), scores
def extract_fourier(x, periods, harmonics=1, preserve_linear_trend=True):
    """Fit sinusoidal terms jointly; subtract ONLY the Fourier part."""
    x = _as_series(x)
    periods = sorted({int(p) for p in periods})
    if not periods:
        return x.copy(), np.zeros_like(x), {"harmonics": harmonics, "periods": []}
    nuisance = _baseline_matrix(len(x), linear=preserve_linear_trend)
    seasonal = _fourier_basis(len(x), periods, harmonics=harmonics)
    # QR/SVD least-squares tolerates harmonic overlap (e.g. periods 12 and 24).
    coeff = np.linalg.lstsq(np.column_stack((nuisance, seasonal)), x, rcond=None)[0]
    fitted = seasonal @ coeff[nuisance.shape[1]:]
    fitted = fitted - np.mean(fitted)  # do not change sample mean
    adjusted = x - fitted
    return adjusted, fitted, {"periods": periods, "harmonics": harmonics,
                               "removed_variance_fraction": float(np.var(fitted)/np.var(x))
                                if np.var(x) > 0 else 0.0}
