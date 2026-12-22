"""Decision thresholds. All of them are chosen on validation data only."""
import numpy as np

from ..metrics import decide, exact

# Event thresholds: steps of 0.05 and, for the upper end, the logistic function of -3, -2.75, ..., 10.
EVENT_GRID = np.unique(np.concatenate([np.round(np.arange(0.05, 0.96, 0.05), 2), np.round(1 / (1 + np.exp(-np.arange(-3, 10.01, 0.25))), 6)]))
GATE_GRID = np.round(np.concatenate([np.arange(0.05, 0.96, 0.05), [0.97, 0.98, 0.99, 0.995, 0.999]]), 3)
GATE_GRID_FINE = np.round(np.concatenate([np.arange(0.01, 0.995, 0.01), [0.995, 0.999]]), 3)


def select_event_thresholds(peaks, base, true_base, true_events, grid=EVENT_GRID, passes=3):
    """One threshold per event type by coordinate ascent on the exact match, starting from 0.5.
    peaks (N, 5): highest probability of each type in the series; base (N,): predicted base index."""
    def score(thresholds):
        return round(float(exact(base, decide(peaks, base, thresholds), true_base, true_events).mean()), 4)
    thresholds = [0.5] * peaks.shape[1]
    best = score(thresholds)
    for _ in range(passes):
        for j in range(len(thresholds)):
            for t in grid:
                candidate = thresholds[:j] + [float(t)] + thresholds[j + 1:]
                value = score(candidate)
                if value > best:
                    best, thresholds = value, candidate
    return thresholds, best


def gated_exact(gate_score, threshold, network_exact, stationary):
    """Per series: is the decision exact once the gate is applied. Where the gate fires the decision is
    (stationary, no event), which is exact for the event-free stationary series only."""
    return np.where(np.asarray(gate_score) >= threshold, stationary, network_exact)


def select_gate_threshold_best(gate_score, network_exact, stationary, validation_share, grid=GATE_GRID):
    """Threshold with the highest exact match of the gated decision. The event-free stationary series (`stationary` true) keep
    the weight they have in the validation set (`validation_share`), however many of them are scored. Ties go to the larger value."""
    stationary = np.asarray(stationary, bool)

    def score(t):
        ok = gated_exact(gate_score, t, network_exact, stationary)
        return validation_share * float(ok[stationary].mean()) + (1 - validation_share) * float(ok[~stationary].mean())
    return max((score(t), float(t)) for t in grid)[1]


def select_gate_threshold_youden(gate_score, stationary, grid=GATE_GRID_FINE):
    """Threshold with the highest Youden index of the gate itself (recall minus false-alarm rate). Ties go to the larger value."""
    stationary, gate_score = np.asarray(stationary, bool), np.asarray(gate_score, float)
    return max((float((gate_score[stationary] >= t).mean() - (gate_score[~stationary] >= t).mean()), float(t)) for t in grid)[1]
