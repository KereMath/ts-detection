"""Reproduces the result tables of the README on the test data package.

    python scripts/reproduce.py --data <test package>                          # every table
    python scripts/reproduce.py --data <test package> --table main location    # some of them

Tables
  main          series-level measures on the four test sets, with and without the gate; by length; false events
  location      point anomalies and break points of shifts
  stationarity  the stationarity decision on 22,000 + 22,000 series, with the ADF and KPSS rows
  seasonal      seasonal series without and with the seasonality step

With a GPU the networks take minutes; on a CPU the whole run takes a few hours. The classical tests and the seasonality
step run on the CPU in --workers processes; --cache keeps their outputs for a later run.
"""
import argparse
import json
import multiprocessing
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from tsdetect.labels import EVENT_TYPES
from tsdetect.metrics import binary, change_point_f1, event_f1, report
from tsdetect.preprocess import remove_seasonality, znorm

# torch is imported inside the functions that need it: the worker processes of the CPU steps import this file too.

TABLES = ("main", "location", "stationarity", "seasonal")
SETS = {"seen": "Seen combinations", "unseen": "Unseen combinations", "seen_fresh": "Seen combinations, fresh", "unseen_fresh": "Unseen combinations, fresh"}
LENGTHS = ((50, 100), (300, 500), (1000, 2500), (2501, 5000), (5001, 7500), (7501, 10000))
KINDS = {"one_period": "One seasonal period", "two_periods": "Two seasonal periods", "sarma": "Seasonal ARMA", "sarima": "Seasonal ARIMA",
         "control": "No seasonality (control)"}
ALPHA = 0.05                                  # level of the classical tests
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def log(*parts):
    print(*parts, file=sys.stderr, flush=True)


def f(value, digits=3):
    return "" if value is None else f"{value:.{digits}f}"


def show(title, header, rows):
    print(f"\n{title}\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")


class Networks:
    """The released segmentation ensemble and stationarity gate, applied to whole sets."""

    def __init__(self, weights, device, budget):
        import torch
        from safetensors.torch import load_file
        from tsdetect.detector import load_gates, resolve_weights
        from tsdetect.unet import SegmentationUNet
        directory = resolve_weights(weights)
        self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.amp, self.budget = self.device.type == "cuda", budget
        self.unets = []
        for name in self.config["unet"]["files"]:
            model = SegmentationUNet(self.config["unet"]["depth"], self.config["unet"]["levels"])
            model.load_state_dict(load_file(str(directory / name)))
            self.unets.append(model.to(self.device))
        self.gates = load_gates(directory, self.config, self.device)
        self.thresholds = [float(self.config["event_thresholds"][name]) for name in EVENT_TYPES]
        self.gate_thresholds = [("No gate", None)] + [(f"Gate at {t:g}", float(t)) for t in sorted(self.config["gate_thresholds"].values(), reverse=True)]

    def __call__(self, series):
        """Outputs for a set of standardized series: predicted base (N,), predicted event sets (N, 5), detected events, gate score (N,)."""
        from tsdetect.training.data import LevelSet
        from tsdetect.training.gate import score
        from tsdetect.training.unet import ensemble
        u, g = self.config["unet"], self.config["gate"]
        peaks, base, found = ensemble(self.unets, LevelSet(series, u["levels"], 2 ** u["depth"], self.budget), self.device, self.amp, self.thresholds)
        gate = score(self.gates, LevelSet(series, g["levels"], g["multiple"], self.budget), self.device, self.amp)
        return {"base": base.argmax(1), "events": peaks >= np.asarray(self.thresholds)[None, :], "found": found, "gate": gate}


def gated(out, threshold):
    """Decision of the system: where the gate score reaches the threshold the series is stationary and event-free."""
    if threshold is None:
        return out["base"], out["events"]
    fire = out["gate"] >= threshold
    return np.where(fire, 0, out["base"]), out["events"] & ~fire[:, None]


def run(function, items, workers, what):
    """`function` over `items` in worker processes with one numerical thread each; the results in the order of the items."""
    t0, out, saved = time.time(), [], {name: os.environ.get(name) for name in THREADS}
    os.environ.update({name: "1" for name in THREADS})
    try:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            for k, result in enumerate(pool.imap(function, items, chunksize=10), 1):
                out.append(result)
                if k % 2000 == 0:
                    log(f"  {what}: {k} series ({time.time() - t0:.0f} s)")
    finally:
        for name, value in saved.items():
            os.environ.pop(name) if value is None else os.environ.update({name: value})
    return out


# ---------------------------------------------------------------- main table and location
def table_main(sets, networks):
    out = {"sets": {}}
    for name, (data, o) in sets.items():
        row = {"series": len(data)}
        for label, threshold in networks.gate_thresholds:
            r = report(*gated(o, threshold), data.base, data.event_set)
            row[label] = {k: r[k] for k in ("exact_match", "base_accuracy", "event_set_accuracy")}
        out["sets"][name] = row
    labels = [label for label, _ in networks.gate_thresholds]
    show("Series-level measures: exact match / base accuracy / event-set accuracy", ["Test set", "Series"] + labels,
         [[SETS[name], f"{row['series']:,}"] + [" / ".join(f(row[label][k]) for k in ("exact_match", "base_accuracy", "event_set_accuracy")) for label in labels]
          for name, row in out["sets"].items()])
    data, o = sets["seen"]
    exact = (o["base"] == data.base) & (o["events"] == data.event_set).all(1)
    free = ~data.event_set.any(1)

    def false_events(m):
        """Event-free series among `m`, and how many of them received at least one event."""
        count, false = int((m & free).sum()), int(o["events"][m & free].any(1).sum())
        return {"event_free_series": count, "with_false_event": false, "share": round(false / count, 4) if count else None}
    out["by_length"] = {}
    for lo, hi in LENGTHS:
        m = (data.lengths >= lo) & (data.lengths <= hi)
        if m.any():
            out["by_length"][f"{lo}-{hi}"] = {"series": int(m.sum()), "exact_match": round(float(exact[m].mean()), 4), **false_events(m)}
    show("Seen combinations by length, no gate", ["Length", "Series", "Exact match", "Event-free series", "With a false event", "Share"],
         [[k, f"{v['series']:,}", f(v["exact_match"]), f"{v['event_free_series']:,}", f"{v['with_false_event']:,}", f(v["share"])] for k, v in out["by_length"].items()])
    out["false_events"] = false_events(np.ones(len(data), bool))
    print(f"\nEvent-free series of the seen set that received at least one event: {out['false_events']['with_false_event']:,} of "
          f"{out['false_events']['event_free_series']:,} ({f(out['false_events']['share'])})")
    return out


def table_location(sets):
    out = {name: {"point_anomaly": event_f1(data.events, o["found"], "point_anomaly", 0), "shift_break_points": change_point_f1(data.events, o["found"], 5)}
           for name, (data, o) in sets.items()}

    def cells(r):
        return [f"{r['true']:,}", f"{r['predicted']:,}", f(r["precision"]), f(r["recall"]), f(r["f1"])]
    for key, title in (("point_anomaly", "Point anomalies, zero tolerance"), ("shift_break_points", "Break points of shifts, within 5 points")):
        show(f"Location. {title}", ["Test set", "True", "Detected", "Precision", "Recall", "F1"], [[SETS[name]] + cells(row[key]) for name, row in out.items()])
    return out


# ---------------------------------------------------------------- stationarity decision
def adf_kpss(x):
    """p-values of the ADF test (null hypothesis: unit root) and of the KPSS test (null hypothesis: stationarity),
    both with a constant, on a standardized series; nan where a test fails."""
    from statsmodels.tsa.stattools import adfuller, kpss
    out = [np.nan, np.nan]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for j, test in enumerate((lambda: adfuller(x, regression="c", autolag="AIC")[1], lambda: kpss(x, regression="c", nlags="auto")[1])):
            try:
                out[j] = float(test())
            except Exception:
                pass
    return out


def table_stationarity(root, networks, workers, cache):
    from tsdetect.training.data import GateFile
    data = GateFile(root / "stationarity" / "series.npz")
    truth = data.label == 1
    kept = cache / "stationarity_adf_kpss.npy" if cache else None
    if kept and kept.exists():
        p = np.load(kept)
    else:
        log(f"ADF and KPSS on {len(data):,} series, {workers} processes")
        p = np.array(run(adf_kpss, (data[i] for i in range(len(data))), workers, "classical tests"), np.float64)
        if kept:
            np.save(kept, p)
    assert len(p) == len(data)
    adf = p[:, 0] < ALPHA                    # unit root rejected: stationary
    kpss = ~(p[:, 1] < ALPHA)                # stationarity not rejected: stationary
    log("networks on the stationarity set")
    o = networks(data)
    network = (o["base"] == 0) & ~o["events"].any(1)
    said = {"ADF": adf, "KPSS": kpss, "ADF or KPSS": adf | kpss, "Segmentation network alone": network}
    for label, threshold in networks.gate_thresholds[1:]:
        said[f"This system, g{label[1:]}"] = network | (o["gate"] >= threshold)
    for label, threshold in networks.gate_thresholds[1:]:
        said[f"Gate alone, at {threshold:g}"] = o["gate"] >= threshold
    out = {"stationary_event_free": int(truth.sum()), "other": int((~truth).sum()), "failed_tests": int(np.isnan(p).sum()), "methods": {}}
    for name, answer in said.items():
        b = binary(truth, answer.astype(float), 0.5)
        out["methods"][name] = {k: b[k] for k in ("tp", "fn", "fp", "tn", "precision", "recall", "f1")}
    show(f"Stationarity decision: {out['stationary_event_free']:,} event-free stationary series against {out['other']:,} others",
         ["Method", "Precision", "Recall", "F1"], [[name, f(r["precision"]), f(r["recall"]), f(r["f1"])] for name, r in out["methods"].items()])
    return out


# ---------------------------------------------------------------- seasonal series
def table_seasonal(root, networks, workers, cache):
    from tsdetect.training.data import LabelledSet
    data = LabelledSet(root / "seasonal")
    raw = [data.raw(i) for i in range(len(data))]
    kept = cache / "seasonal_step.npz" if cache else None
    if kept and kept.exists():
        z = np.load(kept)
        adjusted, periods = np.split(z["values"], np.cumsum(data.lengths)[:-1]), json.loads(str(z["periods"]))
    else:
        log(f"seasonality step on {len(data):,} series, {workers} processes")
        step = run(remove_seasonality, raw, workers, "seasonality step")
        adjusted, periods = [a for a, _ in step], [p for _, p in step]
        if kept:
            np.savez(kept, values=np.concatenate(adjusted), periods=json.dumps(periods))
    log("networks on the seasonal series, without and with the seasonality step")
    versions = {"without": networks([znorm(x) for x in raw]), "with": networks([znorm(x) for x in adjusted])}
    kind = np.array([r["kind"] for r in data.records])
    period_ok = np.array([sorted(p) == sorted(r["periods"]) for p, r in zip(periods, data.records)])
    reported = np.array([len(p) > 0 for p in periods])
    out = {}
    for name in KINDS:
        m = kind == name
        row = {"series": int(m.sum()), "period_reported": int(reported[m].sum())}
        if name != "control":
            row["periods_found_exactly"] = int(period_ok[m].sum())
        for version, o in versions.items():
            set_ok = (o["events"] == data.event_set).all(1)[m]
            row[version] = {"event_set_accuracy": round(float(set_ok.mean()), 4)}
            if (data.base[m] >= 0).all():                       # the base type of the seasonal ARIMA series is not defined
                base_ok = (o["base"] == data.base)[m]
                row[version].update(base_accuracy=round(float(base_ok.mean()), 4), exact_match=round(float((base_ok & set_ok).mean()), 4))
        out[name] = row
    show("Seasonal series: exact match of base type and event, without -> with the seasonality step",
         ["Series", "Count", "Exact match", "Base accuracy", "Event-set accuracy", "Periods found exactly", "A period reported"],
         [[KINDS[name], f"{row['series']:,}"] + [f"{f(row['without'].get(k))} -> {f(row['with'].get(k))}" for k in ("exact_match", "base_accuracy", "event_set_accuracy")]
          + ["" if name == "control" else f"{row['periods_found_exactly']:,}", f"{row['period_reported']:,}"] for name, row in out.items()])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="the unzipped test data package")
    p.add_argument("--table", nargs="+", default=list(TABLES), choices=TABLES)
    p.add_argument("--weights", default=None, help="weights directory or Hugging Face model id (default: ./weights)")
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    p.add_argument("--budget", type=int, default=320_000)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="processes of the classical tests and the seasonality step")
    p.add_argument("--cache", default=None, help="directory that keeps the outputs of the classical tests and the seasonality step")
    p.add_argument("--out", default=None, help="write every number to this JSON file")
    a = p.parse_args()
    root, cache = Path(a.data), Path(a.cache) if a.cache else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    networks = Networks(a.weights, a.device, a.budget)
    log(f"device {networks.device}")
    out = {}
    if {"main", "location"} & set(a.table):
        from tsdetect.training.data import LabelledSet
        sets = {}
        for name in SETS:
            log(f"networks on {name}")
            data = LabelledSet(root / name)
            sets[name] = (data, networks(data))
        if "main" in a.table:
            out["main"] = table_main(sets, networks)
        if "location" in a.table:
            out["location"] = table_location(sets)
        del sets
    if "stationarity" in a.table:
        out["stationarity"] = table_stationarity(root, networks, a.workers, cache)
    if "seasonal" in a.table:
        out["seasonal"] = table_seasonal(root, networks, a.workers, cache)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
