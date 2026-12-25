"""The independent CNN-BiLSTM event models of BeTiSe as an alternative source of events.

The models and their code are by Pınar Cemre Yazıcı (`betise_event_models/`, unchanged). There are six networks, one per
event type: the five event types of the detector and contextual anomalies. Each network takes the series as given, applies
its own preprocessing and decides on its own. This module loads them and turns their outputs into the detector's events.
"""
import numpy as np

from .labels import CONTEXTUAL, EVENT_TYPES

FEATURES = EVENT_TYPES + (CONTEXTUAL,)
MIN_TORCH = (2, 5)          # requirement of the event models


def load(features, device):
    """The models of the given event types: {event type: model}."""
    import torch
    version = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
    if version < MIN_TORCH:
        raise RuntimeError(f"the CNN-BiLSTM event models need torch {MIN_TORCH[0]}.{MIN_TORCH[1]} or newer; this is torch {torch.__version__}")
    from .betise_event_models import EventModels
    return EventModels(features=tuple(features), device=str(device)).models


def events(outputs):
    """Outputs of the models, {event type: result of `predict`} -> list of Event, in the order of `detector.regions`.

    point anomaly                   one event per flagged time step
    collective, contextual anomaly  one event per interval; `location` is its start
    shift                           one event per change point: the first time step of the new regime
    `score` is the highest score of the model inside the event."""
    from .detector import Event
    out = []
    for name, result in outputs.items():
        p = result["probabilities"]
        for item in result["events"]:
            start, end = (int(item), int(item) + 1) if np.isscalar(item) else (int(item[0]), int(item[1]))
            out.append(Event(name, start, end, start, round(float(p[start:end].max()), 4)))
    return sorted(out, key=lambda e: (e.start, e.type))


def scores(outputs, names=EVENT_TYPES):
    """Scores of the models at every time step, (len(names), n): anomaly scores, and boundary scores for the shifts."""
    return np.stack([np.asarray(outputs[name]["probabilities"], dtype=np.float32) for name in names])
