"""Series-level and location measures. A label is a base type and a set of event types."""
import numpy as np

from .labels import EVENT_TYPES, SHIFT_TYPES


def decide(peaks, base, thresholds):
    """peaks (N, 5): highest probability of each event type in the series; base (N,): base index.
    Returns the predicted event sets as a boolean array (N, 5)."""
    return np.asarray(peaks) >= np.asarray(thresholds, dtype=float)[None, :]


def exact(pred_base, pred_events, true_base, true_events):
    """Per series: base type and the whole event set correct."""
    return (np.asarray(pred_base) == np.asarray(true_base)) & (np.asarray(pred_events) == np.asarray(true_events)).all(1)


def report(pred_base, pred_events, true_base, true_events):
    """Exact match, base accuracy, event-set accuracy and the F1 of every event type."""
    pred_events, true_events = np.asarray(pred_events, bool), np.asarray(true_events, bool)
    base_ok = np.asarray(pred_base) == np.asarray(true_base)
    set_ok = (pred_events == true_events).all(1)
    tp = (pred_events & true_events).sum(0)
    fp = (pred_events & ~true_events).sum(0)
    fn = (~pred_events & true_events).sum(0)
    f1 = {name: (round(float(2 * tp[j] / (2 * tp[j] + fp[j] + fn[j])), 4) if true_events[:, j].any() else None)
          for j, name in enumerate(EVENT_TYPES)}
    count = true_events.sum(1)
    return {"n": int(len(base_ok)), "exact_match": round(float((base_ok & set_ok).mean()), 4),
            "base_accuracy": round(float(base_ok.mean()), 4), "event_set_accuracy": round(float(set_ok.mean()), 4), "f1": f1,
            "exact_match_by_event_count": {str(k): round(float((base_ok & set_ok)[count == k].mean()), 4) for k in sorted(set(count.tolist()))}}


def binary(truth, score, threshold):
    """Counts and rates of the decision `score >= threshold` against a boolean truth."""
    truth, said = np.asarray(truth, bool), np.asarray(score) >= threshold
    tp, fp, fn, tn = int((truth & said).sum()), int((~truth & said).sum()), int((truth & ~said).sum()), int((~truth & ~said).sum())
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"threshold": float(threshold), "tp": tp, "fn": fn, "fp": fp, "tn": tn, "precision": precision, "recall": recall,
            "accuracy": (tp + tn) / max(1, len(truth)), "f1": f1}


def rates(tp, predicted, true):
    """Precision, recall and F1 from the number of matches, of predictions and of true items."""
    return {"tp": int(tp), "predicted": int(predicted), "true": int(true), "precision": tp / predicted if predicted else None,
            "recall": tp / true if true else None, "f1": 2 * tp / (predicted + true) if predicted + true else None}


def matched(true, predicted, tolerance):
    """Size of the largest one-to-one matching (Hungarian algorithm) of true and predicted positions at most `tolerance` apart."""
    if not len(true) or not len(predicted):
        return 0
    from scipy.optimize import linear_sum_assignment
    cost = np.abs(np.subtract.outer(np.asarray(true, float), np.asarray(predicted, float)))
    cost[cost > tolerance] = 1e9
    rows, columns = linear_sum_assignment(cost)
    return int((cost[rows, columns] <= tolerance).sum())


def event_f1(events, found, name="point_anomaly", tolerance=0):
    """Event-level precision, recall and F1 of one event type over a set of series.

    events  per series, the true events [type, start, end]
    found   per series, the detected events (Event)
    A true event at `start` and a detected event at `location` are matched one to one inside a series when they are at most
    `tolerance` points apart. Detected events count in every series, also where the type is absent."""
    tp = true = predicted = 0
    for ev, fo in zip(events, found):
        g = [a for t, a, _ in ev if t == name]
        p = [e.location for e in fo if e.type == name]
        tp, true, predicted = tp + matched(g, p, tolerance), true + len(g), predicted + len(p)
    return rates(tp, predicted, true)


def change_point_f1(events, found, tolerance=5):
    """Precision, recall and F1 of the break points of shifts, counted as in the TCPD benchmark (van den Burg and Williams, 2020).

    The true change points are the break points of the three shift types, the detected ones the locations of the detected
    shifts (region midpoints), all types together. In the order of the series, every break point takes the nearest detected
    change point within `tolerance` that is not taken yet. Whatever lies within `tolerance` of a point or collective anomaly
    is ignored, true and detected alike."""
    tp = true = predicted = 0
    for ev, fo in zip(events, found):
        ignored = [(a - tolerance, max(b, a + 1) - 1 + tolerance) for t, a, b in ev if t not in SHIFT_TYPES]

        def counted(k):
            return not any(lo <= k <= hi for lo, hi in ignored)
        g = sorted(a for t, a, _ in ev if t in SHIFT_TYPES and counted(a))
        p = sorted(e.location for e in fo if e.type in SHIFT_TYPES and counted(e.location))
        taken = set()
        for a in g:
            near = [(abs(k - a), j) for j, k in enumerate(p) if j not in taken and abs(k - a) <= tolerance]
            if near:
                taken.add(min(near)[1])
        tp, true, predicted = tp + len(taken), true + len(g), predicted + len(p)
    return rates(tp, predicted, true)
