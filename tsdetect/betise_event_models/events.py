import numpy as np


def intervals(mask):
    edges = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return np.column_stack((np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def remove_short_runs(mask, k):
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros(len(mask), dtype=np.int64)
    for start,end in intervals(mask):
        if end-start>=k:
            out[start:end]=1
    return out
