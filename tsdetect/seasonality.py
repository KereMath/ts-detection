"""Seasonality detection and extraction: the first step of the detector.

Author : Pınar Cemre Yazıcı (BeTiSe project, https://github.com/ismailguzel/betise).
Source : the author's notebook BeTiSe_Seasonality_Detection_Extraction_Pipeline.ipynb,
         code cells 2, 4, 6 and 8. Cell 4 (period evidence) is the version the author
         revised on 20 December 2026: a linear trend and at most one level shift are removed before the
         period evidence is computed.
License: MIT, see third_party/betise/LICENSE.

The code below is the author's code, with two changes. Two print statements that ran at import were
removed. Since tsdetect 1.1.2 the seasonal ARMA candidates are fitted with _LeanSARIMAX (defined below
the imports), which leaves out a smoothing pass whose output the code never reads; the fitted parameters,
the forecast errors and every result are the same. Entry point: process_seasonality(x, cfg=CFG).
"""
# flake8: noqa
from dataclasses import dataclass, asdict
from pathlib import Path
import ast
import json
import warnings

import numpy as np
import pandas as pd
from scipy.signal import detrend as scipy_detrend, lfilter
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace import kalman_filter as _kalman_filter
from statsmodels.tsa.statespace.sarimax import SARIMAX


# Not the author's code (added in tsdetect 1.1.2). A fitted seasonal ARMA candidate is read below for
# its parameters and for its one-step forecast errors and their variances, nothing else. The stock
# fit ends with a smoothing pass that stores several matrices of the size of the state for every time
# step: about 5 GB for 6,000 points and a period of 52. This model ends the fit with the filtering pass
# alone and keeps the forecast errors, so the numbers read below are the same and the memory is not used.
_KEPT_BY_FIT = (_kalman_filter.MEMORY_NO_PREDICTED | _kalman_filter.MEMORY_NO_FILTERED
                | _kalman_filter.MEMORY_NO_GAIN | _kalman_filter.MEMORY_NO_SMOOTHING
                | getattr(_kalman_filter, "MEMORY_NO_STD_FORECAST", 0))


class _LeanSARIMAX(SARIMAX):
    def smooth(self, params, *args, **kwargs):
        kwargs.setdefault("conserve_memory", _KEPT_BY_FIT)
        return self.filter(params, *args, **kwargs)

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


# ---- period evidence (cell 4, revised) ----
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


def _trend_shift_view(x):
    """Detection only: remove a linear trend and at most one level shift."""
    n = len(x)
    y = scipy_detrend(x, type="linear")
    rss = float(y @ y)
    if n < 10 or rss <= 1e-12:
        return y

    # Search the interior for a step after projecting out intercept and trend.
    t = np.arange(n, dtype=float) - (n - 1) / 2
    k = np.arange(n // 10, n - n // 10)
    step_norm_sq = k * (n - k) / n - (k * (n - k) / 2)**2 / (t @ t)
    gain = np.cumsum(y)[k - 1]**2 / step_norm_sq
    j = int(np.argmax(gain))
    score = n * np.log(rss / max(rss - gain[j], 1e-12)) - 2 * np.log(n)
    if score < 10.0:
        return y

    step = scipy_detrend((np.arange(n) >= k[j]).astype(float), type="linear")
    return y - step * ((y @ step) / (step @ step))


def detect_deterministic_periods(x, cfg=CFG):
    """MSTL/STL votes from the reference notebook. Returns periods, score table."""
    x = _as_series(x)
    candidates = _candidate_grid(len(x), cfg)
    z = _trend_shift_view(x)
    rows = []
    for s in candidates:
        ac = _acf(x, s)
        power = _power_share(z, s, cfg)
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
            scores.loc[i, "bic_improvement"] = _fourier_bic_gain(z, s)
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


# ---- seasonal ARMA evidence (cell 6) ----
def _shared_window_bic(fit, start):
    """The reference notebook's late-window Gaussian innovation BIC proxy."""
    e = np.asarray(fit.filter_results.forecasts_error, dtype=float)[0, start:]
    v = np.asarray(fit.filter_results.forecasts_error_cov, dtype=float)[0, 0, start:]
    if len(e) < 30 or not np.all(np.isfinite(e) & np.isfinite(v) & (v > 1e-12)):
        return np.nan
    log_score = -0.5*np.sum(np.log(2*np.pi*v) + e*e/v)
    return float(-2*log_score + len(fit.params)*np.log(len(e)))


def _fit_arma_candidate(x, seasonal_order, shared_start, cfg):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = _LeanSARIMAX(x, order=cfg.stochastic_baseline_order,
                               seasonal_order=seasonal_order, trend="n",
                               simple_differencing=False,
                               enforce_stationarity=False, enforce_invertibility=False).fit(
                                   disp=False, maxiter=cfg.stochastic_maxiter)
        converged = bool(fit.mle_retvals.get("converged", True))
        value = _shared_window_bic(fit, shared_start) if converged else np.nan
        if not np.isfinite(value):
            return None, np.nan, "not_converged_or_invalid_score"
        return fit, value, ""
    except (ValueError, np.linalg.LinAlgError, FloatingPointError, IndexError) as exc:
        return None, np.nan, f"{type(exc).__name__}: {exc}"


def propose_stochastic_period(x, cfg=CFG):
    """At most one proposed period, its best fitted filter, and fit diagnostics."""
    x = _as_series(x)
    valid = _candidate_grid(len(x), cfg)
    columns = ["period", "model", "acf_abs", "acf_local_peak", "bic_gain",
               "bic_common_window", "error"]
    if not valid:
        return None, pd.DataFrame(columns=columns)
    preprocessed = _spectrum_view(x, cfg)
    cutoff = cfg.stochastic_acf_multiplier * 2/np.sqrt(len(x))
    candidates = sorted(((s, abs(_acf(x, s)), _acf_local_peak(preprocessed, s))
                         for s in valid), key=lambda r: r[1], reverse=True)
    candidates = [(s, a, peak) for s, a, peak in candidates if np.isfinite(a) and a >= cutoff]
    candidates = candidates[:cfg.stochastic_acf_candidates]
    # Use the same scoring window for all seasonal candidates and the null.
    start = max(2*max(valid)+10, 20)
    if len(x)-start < 30:
        return None, pd.DataFrame([{"period": np.nan, "model": "insufficient_window",
                                    "error": "Fewer than 30 common-window observations"}])
    base_fit, base_bic, base_error = _fit_arma_candidate(x, (0, 0, 0, 0), start, cfg)
    rows = [dict(period=np.nan, model="ARMA_null", acf_abs=np.nan,
                 acf_local_peak=np.nan, bic_gain=np.nan,
                 bic_common_window=base_bic, error=base_error)]
    best = None
    if not np.isfinite(base_bic):
        return None, pd.DataFrame(rows)
    for s, acf_abs, peak in candidates:
        for name, p, q in (("seasonal_AR_D0", 1, 0),
                           ("seasonal_MA_D0", 0, 1),
                           ("seasonal_ARMA_D0", 1, 1)):
            fit, bic, err = _fit_arma_candidate(x, (p, 0, q, s), start, cfg)
            gain = float(base_bic-bic) if np.isfinite(bic) else np.nan
            rows.append(dict(period=s, model=name, acf_abs=acf_abs,
                             acf_local_peak=peak, bic_gain=gain,
                             bic_common_window=bic, error=err))
            if (np.isfinite(gain) and gain >= cfg.stochastic_min_bic_gain
                    and peak >= cfg.stochastic_min_acf_local_peak
                    and (best is None or gain > best["bic_gain"])):
                best = dict(period=s, P=p, Q=q, model=name,
                            bic_gain=gain, acf_local_peak=peak, fit=fit)
    return best, pd.DataFrame(rows)


def _seasonal_filter(x, proposal):
    """Inverse of estimated (1 - Phi B^s)/(1 + Theta B^s), as a *filter*."""
    s, P, Q = (int(proposal[k]) for k in ("period", "P", "Q"))
    fit = proposal["fit"]
    params = dict(zip(fit.param_names, fit.params))
    phi = float(params.get(f"ar.S.L{s}", 0.0)) if P else 0.0
    theta = float(params.get(f"ma.S.L{s}", 0.0)) if Q else 0.0
    num = np.zeros(s+1)
    den = np.zeros(s+1)
    num[0] = den[0] = 1.0
    num[s] = -phi
    den[s] = theta
    adjusted = lfilter(num, den, x)
    if not np.all(np.isfinite(adjusted)):
        raise ValueError("Seasonal ARMA filtering produced non-finite observations")
    detail = dict(period=s, seasonal_ar=phi, seasonal_ma=theta,
                  P=P, Q=Q, bic_gain=float(proposal["bic_gain"]),
                  initial_transient_observations=min(2*s, len(x)//4))
    return adjusted, detail


# ---- Fourier extraction and pipeline (cell 8) ----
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


def _sarima_candidate_heuristic(x, s, cfg):
    """EXPERIMENTAL series-only diagnostic, NOT a valid SARIMA unit-root test.

    Computes lag-s contrasts for *diagnosis only*. No differenced series is
    output or used for Fourier extraction. OFF by default.
    """
    detrended = scipy_detrend(x, type="linear")
    ratio = float(np.var(detrended) / max(np.var(detrended[s:] - detrended[:-s]), 1e-12))
    return bool(abs(_acf(detrended, s)) >= cfg.sarima_acf_cutoff and
                ratio >= cfg.sarima_variance_ratio_cutoff), ratio


def process_seasonality(x, cfg=CFG, *, type_hint=None, period_hint=None):
    """End-to-end **inference** (no metadata required).

    Parameters
    ----------
    x : 1-D numeric array
    type_hint, period_hint : optional research-only *oracle* overrides.
       Accepted types: 'single_seasonality','multiple_seasonality','sarma','sarima'.
       NEVER pass truth hints when measuring automatic detection accuracy.

    Returns a dict with original/adjusted/removed arrays, detected periods,
    type, method, candidate/fitting diagnostics and nonfatal warnings.
    Never changes original time indices or series length.
    """
    x = _as_series(x)
    valid = _candidate_grid(len(x), cfg)
    result = {"original": x.copy(), "adjusted": x.copy(),
              "removed": np.zeros_like(x), "periods": [],
              "seasonality_type": "none", "transformation": "identity",
              "status": "ok", "warnings": [],
              "period_scores": pd.DataFrame(), "stochastic_scores": pd.DataFrame(),
              "diagnostics": {}, "used_oracle_hint": bool(type_hint is not None or period_hint is not None)}
    if not valid:
        result["status"] = "insufficient_length"
        result["warnings"].append("No candidate has six cycles in this series length")
        return result
    periods_det, score_det = detect_deterministic_periods(x, cfg)
    result["period_scores"] = score_det
    # Save costly SARIMAX model comparisons for cases where deterministic
    # voting found no period, or a user explicitly requests SARMA routing.
    if not periods_det or type_hint == "sarma":
        proposal, score_stoch = propose_stochastic_period(x, cfg)
    else:
        proposal, score_stoch = None, pd.DataFrame()
    result["stochastic_scores"] = score_stoch
    result["diagnostics"]["deterministic_periods"] = list(periods_det)
    result["diagnostics"]["stochastic_proposal"] = (
        {key: proposal[key] for key in ("period", "model", "bic_gain", "acf_local_peak")}
        if proposal else None)

    if type_hint is not None:
        if type_hint not in ("single_seasonality", "multiple_seasonality", "sarma", "sarima"):
            raise ValueError("Unsupported type_hint")
        chosen_type = type_hint
    elif len(periods_det) >= 2:
        chosen_type = "multiple_seasonality"
    elif len(periods_det) == 1:
        # In the old 200-series experiment deterministic detection succeeded
        # on single/multiple but missed SARMA. Prefer deterministic on overlap.
        chosen_type = "single_seasonality"
    elif proposal is not None:
        chosen_type = "sarma"
        if cfg.auto_sarima_heuristic:
            probable, ratio = _sarima_candidate_heuristic(x, int(proposal["period"]), cfg)
            result["diagnostics"]["sarima_variance_ratio"] = ratio
            if probable:
                chosen_type = "sarima"
                result["warnings"].append("SARIMA route inferred heuristically, NOT confirmed by a seasonal unit-root test")
    else:
        chosen_type = "none"

    if period_hint is not None:
        if np.isscalar(period_hint):
            periods = [int(period_hint)]
        else:
            periods = sorted({int(s) for s in period_hint})
        if not periods or any(s not in valid for s in periods):
            raise ValueError(f"period_hint must be among valid candidates: {valid}")
    elif chosen_type in ("single_seasonality", "multiple_seasonality"):
        periods = list(periods_det)
    elif chosen_type in ("sarma", "sarima"):
        periods = ([int(proposal["period"])] if proposal else
                   ([int(periods_det[0])] if periods_det else []))
    else:
        periods = []

    if chosen_type == "none":
        return result
    if not periods:
        result["status"] = "undetermined"
        result["warnings"].append("No period could be found for selected route")
        return result
    if chosen_type == "single_seasonality" and len(periods) != 1:
        raise ValueError("Single seasonality requires exactly one period")
    if chosen_type == "multiple_seasonality" and len(periods) < 2:
        raise ValueError("Multiple seasonality requires at least two periods")
    if chosen_type in ("sarma", "sarima") and len(periods) != 1:
        raise ValueError("SARMA/SARIMA routing requires exactly one period")

    result["periods"] = periods
    result["seasonality_type"] = chosen_type
    if chosen_type in ("single_seasonality", "multiple_seasonality", "sarima"):
        harmonics = (cfg.sarima_harmonics if chosen_type == "sarima"
                     else cfg.deterministic_harmonics)
        adjusted, removed, diagnostic = extract_fourier(
            x, periods, harmonics=harmonics,
            preserve_linear_trend=cfg.preserve_linear_trend)
        result["adjusted"], result["removed"] = adjusted, removed
        result["transformation"] = "fourier_subtraction"
        result["diagnostics"]["fourier"] = diagnostic
        if chosen_type == "sarima":
            result["status"] = "experimental"
            result["warnings"].append(
                "Fourier subtraction does NOT remove the SARIMA seasonal unit root; no seasonal differencing performed")
    else:
        # If routed here by a type_hint, the fitted stochastic proposal may
        # be unavailable or refer to the wrong period. Fit exactly the hinted
        # period in that case; still never use true coefficients.
        s = periods[0]
        if proposal is None or int(proposal["period"]) != s:
            result["status"] = "undetermined"
            result["warnings"].append("Could not fit a supported stationary seasonal ARMA model for this period")
            return result
        try:
            adjusted, diagnostics = _seasonal_filter(x, proposal)
        except (ValueError, FloatingPointError) as exc:
            result["status"] = "filter_failed"
            result["warnings"].append(str(exc))
            return result
        result["adjusted"] = adjusted
        result["removed"] = x - adjusted
        result["transformation"] = "sarma_inverse_seasonal_filter"
        result["diagnostics"]["sarma_filter"] = diagnostics
        result["warnings"].append(
            "Filter difference is NOT an additive seasonal signal; initialization and events can be distorted")

    s = periods[0]
    result["diagnostics"]["lag_s_acf_before"] = _acf(x, s)
    result["diagnostics"]["lag_s_acf_after"] = _acf(result["adjusted"], s)
    return result
