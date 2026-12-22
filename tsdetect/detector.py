"""The detector: seasonality extraction, segmentation ensemble, stationarity gate and decision."""
import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .gate import StationarityGate
from .labels import BASE_TYPES, EVENT_TYPES, SHIFT_TYPES
from .preprocess import pack, pad_length, remove_seasonality, znorm
from .unet import SegmentationUNet

DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "weights"


@dataclass
class Event:
    """One detected event: the consecutive time steps where the probability of a type reaches its threshold."""
    type: str
    start: int       # first time step of the region
    end: int         # one past the last time step of the region
    location: int    # point anomaly: time step of the highest probability; shift: midpoint of the region; collective anomaly: start
    score: float     # highest probability inside the region


@dataclass
class Result:
    stationary: bool             # True only for a stationary base with no event and no seasonality
    base: str                    # one of BASE_TYPES
    events: list                 # list of Event
    seasonal_periods: list       # periods found and removed by the seasonality step
    gate_score: float            # score of the stationarity gate, between 0 and 1 (nan without a gate)
    base_probabilities: dict     # base type -> probability
    event_probabilities: np.ndarray   # (5, n): rows in the order of EVENT_TYPES
    series: np.ndarray           # the series the networks received (after seasonal extraction)

    @property
    def event_types(self):
        return sorted({e.type for e in self.events})

    def to_dict(self):
        return {"stationary": self.stationary, "base": self.base, "event_types": self.event_types,
                "events": [dataclasses.asdict(e) for e in self.events], "seasonal_periods": self.seasonal_periods,
                "gate_score": round(self.gate_score, 4),
                "base_probabilities": {k: round(v, 4) for k, v in self.base_probabilities.items()}}


def regions(probabilities, thresholds):
    """(5, n) probabilities -> list of Event. A region is a run of consecutive time steps at or above the threshold."""
    out = []
    for j, name in enumerate(EVENT_TYPES):
        p = probabilities[j]
        hit = np.flatnonzero(p >= thresholds[j])
        if not len(hit):
            continue
        cut = np.flatnonzero(np.diff(hit) > 1)
        for start, end in zip(np.r_[hit[0], hit[cut + 1]], np.r_[hit[cut], hit[-1]] + 1):
            start, end = int(start), int(end)
            peak = start + int(p[start:end].argmax())
            if name == "point_anomaly":
                location = peak
            elif name in SHIFT_TYPES:
                location = int(round((start + end - 1) / 2))
            else:
                location = start
            out.append(Event(name, start, end, location, round(float(p[start:end].max()), 4)))
    return sorted(out, key=lambda e: (e.start, e.type))


@dataclass
class StationarityResult:
    stationary: bool             # True when the gate score reaches the threshold and no seasonality is found
    score: float                 # score of the stationarity gate: probability that the series is stationary and event-free
    seasonal_periods: list       # periods found and removed by the seasonality step

    def to_dict(self):
        return {"stationary": self.stationary, "score": round(self.score, 4), "seasonal_periods": self.seasonal_periods}


def resolve_weights(source, patterns=("config.json", "*.safetensors")):
    """A local directory, or a Hugging Face model id; only the files matching `patterns` are downloaded, once, and cached."""
    if source is None:
        source = DEFAULT_WEIGHTS
    if Path(source).is_dir():
        return Path(source)
    if source is DEFAULT_WEIGHTS:
        raise FileNotFoundError(f"no weights directory at {DEFAULT_WEIGHTS}; pass a directory or a Hugging Face model id")
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(str(source), allow_patterns=list(patterns)))


def check_series(series):
    """One-dimensional array of at least 16 finite values."""
    x = np.asarray(series, dtype=float).ravel()
    if len(x) < 16:
        raise ValueError(f"the series has {len(x)} values; at least 16 are needed")
    if not np.isfinite(x).all():
        raise ValueError("the series holds missing or infinite values; fill or remove them first")
    return x


def gate_threshold_value(config, threshold):
    """A threshold given by name ("default", "balanced"), as a number, or None (no gate) -> number or None."""
    if not isinstance(threshold, str):
        return None if threshold is None else float(threshold)
    names = config.get("gate_thresholds", {})
    if threshold not in names:
        raise ValueError(f"unknown gate threshold {threshold!r}; use one of {sorted(names)}, a number or None")
    return float(names[threshold])


def load_gates(directory, config, device):
    gates = []
    for name in config.get("gate", {}).get("files", []):
        model = StationarityGate()
        model.load_state_dict(load_file(str(directory / name)), strict=True)
        gates.append(model.to(device).eval())
    return gates


@torch.no_grad()
def gate_score(gates, config, z, device):
    """Mean probability of the gates for one standardized series."""
    g = config["gate"]
    batch = torch.from_numpy(pack(z, pad_length(len(z), g["levels"], g["multiple"]))).to(device)
    return float(np.mean([torch.sigmoid(model(batch))[0].item() for model in gates]))


class Detector:
    """Loads the networks once; `predict` then describes one series at a time."""

    def __init__(self, weights=None, device=None):
        directory = resolve_weights(weights)
        self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        assert tuple(self.config["base_types"]) == BASE_TYPES and tuple(self.config["event_types"]) == EVENT_TYPES
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.unets = []
        for name in self.config["unet"]["files"]:
            model = SegmentationUNet(self.config["unet"]["depth"], self.config["unet"]["levels"])
            model.load_state_dict(load_file(str(directory / name)), strict=True)
            self.unets.append(model.to(self.device).eval())
        self.gates = load_gates(directory, self.config, self.device)
        self.thresholds = [float(self.config["event_thresholds"][name]) for name in EVENT_TYPES]

    @classmethod
    def from_pretrained(cls, source, device=None):
        return cls(source, device)

    @torch.no_grad()
    def probabilities(self, x):
        """Ensemble outputs for one series: event probabilities (5, n), base probabilities (4,), gate score."""
        z = znorm(x)
        n = len(z)
        u = self.config["unet"]
        batch = torch.from_numpy(pack(z, pad_length(n, u["levels"], 2 ** u["depth"]))).to(self.device)
        events = np.zeros((len(EVENT_TYPES), n), dtype=np.float64)
        base = np.zeros(len(BASE_TYPES), dtype=np.float64)
        for model in self.unets:
            logits, base_logits = model(batch)
            events += (torch.sigmoid(logits) * batch[:, 1:2])[0, :, :n].double().cpu().numpy()
            base += torch.softmax(base_logits, 1)[0].double().cpu().numpy()
        score = gate_score(self.gates, self.config, z, self.device) if self.gates else float("nan")
        return (events / len(self.unets)).astype(np.float32), (base / len(self.unets)).astype(np.float32), score

    def deseasonalize(self, x, candidate_periods=None):
        return remove_seasonality(x, candidate_periods)

    def predict(self, series, deseasonalize=True, candidate_periods=None, gate_threshold="default"):
        """Describe one series.

        series            one-dimensional array of finite values
        deseasonalize     run the seasonality step first
        candidate_periods periods the seasonality step may choose from (default 7, 12, 24, 52)
        gate_threshold    "default" (0.95: general use), "balanced" (0.48: when only the stationarity answer matters),
                          a number, or None to switch the gate off
        """
        x = check_series(series)
        gate_threshold = gate_threshold_value(self.config, gate_threshold)
        periods = []
        if deseasonalize:
            x, periods = self.deseasonalize(x, candidate_periods)
        events, base, score = self.probabilities(x)
        if gate_threshold is not None and score >= gate_threshold:
            base_type, found = "stationary", []
        else:
            base_type, found = BASE_TYPES[int(base.argmax())], regions(events, self.thresholds)
        return Result(stationary=base_type == "stationary" and not found and not periods, base=base_type, events=found,
                      seasonal_periods=periods, gate_score=score,
                      base_probabilities={name: float(p) for name, p in zip(BASE_TYPES, base)},
                      event_probabilities=events, series=x)


class StationarityClassifier:
    """The stationarity gate on its own: is the series stationary and event-free?
    Loads only the gate (about 5 MB); from a Hugging Face model id only those files are downloaded."""

    def __init__(self, weights=None, device=None):
        directory = resolve_weights(weights, ("config.json", "gate_*.safetensors"))
        self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.gates = load_gates(directory, self.config, self.device)
        if not self.gates:
            raise FileNotFoundError(f"no stationarity gate in {directory}")

    @classmethod
    def from_pretrained(cls, source, device=None):
        return cls(source, device)

    def score(self, x):
        """Gate score of one series as it is (no seasonality step)."""
        return gate_score(self.gates, self.config, znorm(x), self.device)

    def predict(self, series, deseasonalize=True, candidate_periods=None, threshold="balanced"):
        """Is the series stationary and event-free?

        series            one-dimensional array of finite values
        deseasonalize     run the seasonality step first; a series with a seasonal period is not stationary
        candidate_periods periods the seasonality step may choose from (default 7, 12, 24, 52)
        threshold         "balanced" (0.48), "default" (0.95: fewer false "stationary" answers) or a number
        """
        x = check_series(series)
        threshold = gate_threshold_value(self.config, threshold)
        if threshold is None:
            raise ValueError("the stationarity classifier needs a threshold")
        periods = []
        if deseasonalize:
            x, periods = remove_seasonality(x, candidate_periods)
        score = self.score(x)
        return StationarityResult(stationary=score >= threshold and not periods, score=score, seasonal_periods=periods)
