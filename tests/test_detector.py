"""The released weights and code against reference outputs of the code that produced the results of the thesis.

The reference values were computed on a GPU; the tolerance covers the difference between devices.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from tsdetect import Detector, seasonality
from tsdetect.detector import regions
from tsdetect.labels import EVENT_TYPES

DATA = np.load(Path(__file__).resolve().parent.parent / "examples" / "examples.npz")
INFO = json.loads(str(DATA["info"]))
CASES = range(len(INFO))


@pytest.fixture(scope="module")
def detector():
    return Detector(device="cpu")


@pytest.mark.parametrize("j", CASES)
@pytest.mark.parametrize("version", ["raw", "adjusted"])
def test_network_and_gate(detector, j, version):
    reference = INFO[j][version]
    x = DATA[f"series_{j}"] if version == "raw" else DATA[f"adjusted_{j}"]
    events, base, gate = detector.probabilities(x)
    assert np.abs(events.max(1) - np.array(reference["peaks"])).max() < 5e-3
    assert np.abs(base - np.array(reference["base_probabilities"])).max() < 5e-3
    assert abs(gate - reference["gate"]) < 5e-3
    result = detector.predict(x, deseasonalize=False, gate_threshold=None)
    assert result.base == reference["base"]
    assert result.event_types == reference["events"]
    found = sorted(([e.type, e.start, e.end] for e in regions(events, detector.thresholds)), key=lambda r: (EVENT_TYPES.index(r[0]), r[1]))
    assert found == reference["regions"]


@pytest.mark.parametrize("j", CASES)
def test_seasonality_step(j):
    x = DATA[f"series_{j}"]
    out = seasonality.process_seasonality(x, cfg=seasonality.CFG)
    assert out["seasonality_type"] == INFO[j]["extractor"]["type"]
    assert [int(p) for p in out["periods"]] == INFO[j]["extractor"]["periods"]
    assert np.abs(np.asarray(out["adjusted"], float) - DATA[f"adjusted_{j}"]).max() < 1e-3 * max(1.0, float(np.std(x)))


@pytest.mark.parametrize("j", CASES)
def test_pipeline(detector, j):
    reference = INFO[j]["adjusted"]
    result = detector.predict(DATA[f"series_{j}"])
    gate_fires = reference["gate"] >= detector.config["gate_thresholds"]["default"]
    base, events = ("stationary", []) if gate_fires else (reference["base"], reference["events"])
    assert (result.base, result.event_types, result.seasonal_periods) == (base, events, INFO[j]["extractor"]["periods"])
    assert result.stationary == (base == "stationary" and not events and not INFO[j]["extractor"]["periods"])


def test_stationarity_classifier(detector):
    from tsdetect import StationarityClassifier
    classifier = StationarityClassifier(device="cpu")
    for j in CASES:
        x = DATA[f"adjusted_{j}"]
        _, _, gate = detector.probabilities(x)
        assert abs(classifier.score(x) - gate) < 1e-6
        for name in ("balanced", "default"):
            answer = classifier.predict(DATA[f"series_{j}"], threshold=name)
            assert answer.seasonal_periods == INFO[j]["extractor"]["periods"]
            assert answer.stationary == (gate >= detector.config["gate_thresholds"][name] and not answer.seasonal_periods)


def test_default_weights(monkeypatch, tmp_path):
    """Without a source: weights/ of the repository; where there is none, the released weights on the Hub."""
    import huggingface_hub
    from tsdetect import detector as module
    assert module.resolve_weights(None) == module.DEFAULT_WEIGHTS
    asked = []
    monkeypatch.setattr(module, "DEFAULT_WEIGHTS", tmp_path / "weights")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, allow_patterns: asked.append((repo, allow_patterns)) or str(tmp_path))
    assert module.resolve_weights(None, ("config.json", "gate_*.safetensors")) == tmp_path
    assert asked == [(module.DEFAULT_REPOSITORY, ["config.json", "gate_*.safetensors"])]


def test_input_checks(detector):
    with pytest.raises(ValueError, match="at least 16"):
        detector.predict(np.arange(10.0))
    with pytest.raises(ValueError, match="missing or infinite"):
        detector.predict(np.r_[np.arange(30.0), np.nan])
    with pytest.raises(ValueError, match="unknown gate threshold"):
        detector.predict(np.arange(30.0), gate_threshold="balance")
