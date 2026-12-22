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
from .preprocess import pack, pad_length, znorm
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


def resolve_weights(source):
    """A local directory, or a Hugging Face model id that is downloaded once and cached."""
    if source is None:
        source = DEFAULT_WEIGHTS
    if Path(source).is_dir():
        return Path(source)
    if source is DEFAULT_WEIGHTS:
        raise FileNotFoundError(f"no weights directory at {DEFAULT_WEIGHTS}; pass a directory or a Hugging Face model id")
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(str(source), allow_patterns=["config.json", "*.safetensors"]))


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
        self.gates = []
        for name in self.config.get("gate", {}).get("files", []):
            model = StationarityGate()
            model.load_state_dict(load_file(str(directory / name)), strict=True)
            self.gates.append(model.to(self.device).eval())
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
        score = float("nan")
        if self.gates:
            g = self.config["gate"]
            batch = torch.from_numpy(pack(z, pad_length(n, g["levels"], g["multiple"]))).to(self.device)
            score = float(np.mean([torch.sigmoid(model(batch))[0].item() for model in self.gates]))
        return (events / len(self.unets)).astype(np.float32), (base / len(self.unets)).astype(np.float32), score

    def deseasonalize(self, x, candidate_periods=None):
        """Seasonality step. Returns the adjusted series and the periods found. On failure the series passes unchanged."""
        from . import seasonality
        cfg = seasonality.CFG
        if candidate_periods is not None:
            cfg = dataclasses.replace(cfg, candidate_periods=tuple(int(p) for p in candidate_periods))
        try:
            out = seasonality.process_seasonality(x, cfg=cfg)
            adjusted = np.asarray(out["adjusted"], dtype=float)
            if len(adjusted) != len(x) or not np.isfinite(adjusted).all():
                return x, []
            return adjusted, [int(p) for p in out["periods"]]
        except Exception:
            return x, []

    def predict(self, series, deseasonalize=True, candidate_periods=None, gate_threshold="default"):
        """Describe one series.

        series            one-dimensional array of finite values
        deseasonalize     run the seasonality step first
        candidate_periods periods the seasonality step may choose from (default 7, 12, 24, 52)
        gate_threshold    "default", "balanced", a number, or None to switch the gate off
        """
        x = np.asarray(series, dtype=float).ravel()
        if len(x) < 16 or not np.isfinite(x).all():
            raise ValueError("the series must have at least 16 finite values")
        periods = []
        if deseasonalize:
            x, periods = self.deseasonalize(x, candidate_periods)
        events, base, score = self.probabilities(x)
        if isinstance(gate_threshold, str):
            gate_threshold = self.config.get("gate_thresholds", {}).get(gate_threshold)
        if gate_threshold is not None and score >= float(gate_threshold):
            base_type, found = "stationary", []
        else:
            base_type, found = BASE_TYPES[int(base.argmax())], regions(events, self.thresholds)
        return Result(stationary=base_type == "stationary" and not found and not periods, base=base_type, events=found,
                      seasonal_periods=periods, gate_score=score,
                      base_probabilities={name: float(p) for name, p in zip(BASE_TYPES, base)},
                      event_probabilities=events, series=x)
