"""Series-level measures. A label is a base type and a set of event types."""
import numpy as np

from .labels import EVENT_TYPES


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
