"""Run the detector on the ten example series and print what it finds next to the true label.

    python examples/quickstart.py
"""
import json
from pathlib import Path

import numpy as np

from tsdetect import Detector

data = np.load(Path(__file__).with_name("examples.npz"))
info = json.loads(str(data["info"]))
detector = Detector()
for j, example in enumerate(info):
    x = data[f"series_{j}"]
    result = detector.predict(x)
    truth = example["truth"]
    print(f"series {j} ({len(x)} points)")
    print(f"  truth : {truth['base']}, events {truth['events']}, seasonal periods {truth['seasonal_periods']}")
    print(f"  found : {result.base}, events {result.event_types}, seasonal periods {result.seasonal_periods}, "
          f"stationary {result.stationary}")
    for event in result.events:
        print(f"          {event.type} [{event.start}, {event.end}) location {event.location} score {event.score}")
