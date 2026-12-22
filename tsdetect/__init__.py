"""Stationarity, cause and location detection for univariate time series."""
from .labels import BASE_TYPES, EVENT_TYPES

__all__ = ["Detector", "Event", "Result", "StationarityClassifier", "StationarityResult", "BASE_TYPES", "EVENT_TYPES"]
__version__ = "1.0.0"


def __getattr__(name):
    """The detector, and with it torch, is imported on first use."""
    if name in __all__:
        from . import detector
        return getattr(detector, name)
    raise AttributeError(f"module 'tsdetect' has no attribute {name!r}")
