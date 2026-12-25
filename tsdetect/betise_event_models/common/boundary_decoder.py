from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

MIN_DURATION_PCT = 10
THRESHOLDS = (.10, .20, .30, .40, .50, .60, .70, .80, .90, .95, .98, .99)


def labels_to_events(labels):
    a = np.asarray(labels)
    if (a.ndim != 1 or not len(a) or a[0] != 0 or
            not np.isfinite(a).all() or not np.isin(np.diff(a), [0, 1]).all()):
        raise ValueError('Invalid cumulative regime labels')
    return np.flatnonzero(np.diff(a) == 1) + 1


def boundary_peaks(probabilities):
    """Find competing local maxima, imposing the fixed 10% dwell constraint.

    Timestamp 0 cannot be a change. Leave at least 10% of the sequence after
    the final change; the initial (zero) regime need only be nonempty.
    SciPy's distance rule retains the higher competing peak. Thresholds may
    then be selected using validation only; test labels play no part.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Invalid boundary probabilities')
    n = len(p)
    dwell = (n*MIN_DURATION_PCT+99)//100
    if n-dwell < 1:
        return np.empty(0,dtype=np.int64)
    # Pad only for peak detection so a legal edge peak is not lost.
    # Padded array index equals original time index.
    z = np.r_[-np.inf,p[1:n-dwell+1],-np.inf]
    candidates,_ = find_peaks(z,distance=max(1,dwell),height=min(THRESHOLDS))
    return candidates.astype(np.int64)


def decode_events(probabilities, threshold, peaks=None):
    if not 0 < threshold < 1:
        raise ValueError('Threshold must be in (0,1)')
    p = np.asarray(probabilities)
    peaks = boundary_peaks(p) if peaks is None else peaks
    selected = peaks[p[peaks] >= threshold]
    pred = np.zeros(len(p),dtype=np.int64)
    pred[selected] = 1
    return np.cumsum(pred)
