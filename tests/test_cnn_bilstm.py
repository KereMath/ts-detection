"""The CNN-BiLSTM event models: their outputs against reference outputs, and the events the detector builds from them.

The reference values (`cnn_bilstm_reference.json`) are the outputs of the unchanged code and weights of
`tsdetect/betise_event_models` on the ten example series, computed on a CPU with torch 2.6.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from tsdetect import Detector
from tsdetect.betise_event_models import FEATURES, EventModels
from tsdetect.labels import CONTEXTUAL, EVENT_TYPES

ROOT = Path(__file__).resolve().parent
DATA = np.load(ROOT.parent / "examples" / "examples.npz")
INFO = json.loads(str(DATA["info"]))
REFERENCE = json.loads((ROOT / "cnn_bilstm_reference.json").read_text(encoding="utf-8"))["series"]
CASES = range(len(INFO))


@pytest.fixture(scope="module")
def detector():
    return Detector(device="cpu")


@pytest.fixture(scope="module")
def models():
    return EventModels(device="cpu")


def listed(events, name):
    """Events of one type in the form the model of that type gives them: time steps, or [start, end] intervals."""
    found = [e for e in events if e.type == name]
    if name in ("collective_anomaly", CONTEXTUAL):
        return [[e.start, e.end] for e in found]
    return [e.start for e in found]


def test_labels():
    assert set(FEATURES) == set(EVENT_TYPES) | {CONTEXTUAL}


@pytest.mark.parametrize("j", CASES)
def test_models_against_reference(models, j):
    outputs = models.predict(DATA[f"series_{j}"])
    for name in FEATURES:
        assert abs(float(outputs[name]["probabilities"].max()) - REFERENCE[j][name]["peak"]) < 5e-3
        assert outputs[name]["events"] == REFERENCE[j][name]["events"]


@pytest.mark.parametrize("j", CASES)
def test_events_from_models(detector, models, j):
    x = DATA[f"series_{j}"]
    outputs = models.predict(x)
    default = detector.predict(x, deseasonalize=False, gate_threshold=None)
    result = detector.predict(x, deseasonalize=False, gate_threshold=None, events="cnn_bilstm", contextual=True)
    assert (result.base, result.gate_score, result.event_source) == (default.base, default.gate_score, "cnn_bilstm")
    for name in FEATURES:
        assert listed(result.events, name) == outputs[name]["events"]
    for e in result.events:
        assert 0 <= e.start < e.end <= len(x) and e.location == e.start and 0 <= e.score <= 1
    assert result.events == sorted(result.events, key=lambda e: (e.start, e.type))
    assert result.event_probabilities.shape == (len(EVENT_TYPES), len(x)) and result.contextual_probabilities.shape == (len(x),)
    for k, name in enumerate(EVENT_TYPES):
        assert np.array_equal(result.event_probabilities[k], outputs[name]["probabilities"])
    assert result.stationary == (result.base == "stationary" and not result.events)


@pytest.mark.parametrize("j", CASES)
def test_contextual_is_added_to_either_source(detector, models, j):
    x = DATA[f"series_{j}"]
    default = detector.predict(x, deseasonalize=False, gate_threshold=None)
    result = detector.predict(x, deseasonalize=False, gate_threshold=None, contextual=True)
    assert default.event_source == result.event_source == "unet" and default.contextual_probabilities is None
    assert [e for e in result.events if e.type != CONTEXTUAL] == default.events
    assert listed(result.events, CONTEXTUAL) == models.predict(x)[CONTEXTUAL]["events"]
    assert np.array_equal(result.event_probabilities, default.event_probabilities)


@pytest.mark.parametrize("j", CASES)
def test_gate_covers_the_five_event_types(detector, j):
    x = DATA[f"series_{j}"]
    result = detector.predict(x, events="cnn_bilstm")
    if result.gate_score >= detector.config["gate_thresholds"]["default"]:
        assert result.base == "stationary" and result.events == []
    assert result.seasonal_periods == INFO[j]["extractor"]["periods"]


def test_unknown_event_source(detector):
    with pytest.raises(ValueError, match="unknown event source"):
        detector.predict(np.arange(30.0), events="lstm")
