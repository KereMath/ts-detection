"""Stationarity, cause and location detection for univariate time series."""
from .detector import Detector, Event, Result
from .labels import BASE_TYPES, EVENT_TYPES

__all__ = ["Detector", "Event", "Result", "BASE_TYPES", "EVENT_TYPES"]
__version__ = "1.0.0"
