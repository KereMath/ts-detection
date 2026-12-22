"""The location measures on hand-made cases."""
import subprocess
import sys

from tsdetect.detector import Event
from tsdetect.metrics import change_point_f1, event_f1, matched


def found(*items):
    return [Event(name, location, location + 1, location, 1.0) for name, location in items]


def test_matching_is_one_to_one():
    assert matched([10, 20], [10, 11, 21], 1) == 2
    assert matched([10], [12], 1) == 0
    assert matched([], [3], 5) == 0


def test_event_f1_counts_detections_in_every_series():
    events = [[["point_anomaly", 5, 6], ["point_anomaly", 40, 41]], []]
    detected = [found(("point_anomaly", 5), ("point_anomaly", 41)), found(("point_anomaly", 7))]
    r = event_f1(events, detected, "point_anomaly", 0)
    assert (r["tp"], r["predicted"], r["true"]) == (1, 3, 2)
    assert event_f1(events, detected, "point_anomaly", 1)["tp"] == 2


def test_change_point_f1():
    # two break points: one found within 5 points, one missed; a detected change point next to the point anomaly is ignored
    events = [[["mean_shift", 100, 100], ["variance_shift", 300, 300], ["point_anomaly", 200, 201]]]
    detected = [found(("mean_shift", 103), ("trend_shift", 250), ("mean_shift", 204))]
    r = change_point_f1(events, detected, 5)
    assert (r["tp"], r["predicted"], r["true"]) == (1, 2, 2)


def test_cpu_steps_do_not_import_torch():
    """The worker processes of scripts/reproduce.py import these modules; they must stay light."""
    code = "import sys, tsdetect.preprocess, tsdetect.metrics; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
