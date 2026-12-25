"""Describe one series from a file.

    python scripts/predict.py series.csv                        # one value per line, or one comma-separated line
    python scripts/predict.py table.csv --column value          # a table with a header: name of the column to read
    python scripts/predict.py series.csv --gate balanced        # threshold of the stationarity gate
    python scripts/predict.py series.csv --stationarity-only    # only the stationarity answer, from the gate alone
    python scripts/predict.py series.csv --events cnn_bilstm    # the five event types from the CNN-BiLSTM models
    python scripts/predict.py series.csv --contextual           # also look for contextual anomalies
"""
import argparse
import json

import numpy as np

from tsdetect import Detector, StationarityClassifier
from tsdetect.labels import EVENT_SOURCES


def read_series(path, column=None):
    """One series from a text file: plain numbers, or one column of a table with a header."""
    if column is None:
        try:
            return np.loadtxt(path, delimiter=",").ravel()
        except ValueError:
            pass
    import pandas as pd
    table = pd.read_csv(path, sep=None, engine="python")
    if column is None:
        numeric = list(table.select_dtypes("number").columns)
        if len(numeric) != 1:
            raise SystemExit(f"the file has the columns {list(table.columns)}; choose one with --column")
        column = numeric[0]
    if column not in table.columns:
        raise SystemExit(f"no column {column!r}; the file has {list(table.columns)}")
    return table[column].to_numpy(dtype=float)


def gate_value(text):
    if text in ("default", "balanced", "off"):
        return text
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("use default, balanced, off or a number")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--column", default=None, help="column to read when the file is a table with a header")
    p.add_argument("--weights", default=None, help="weights directory or Hugging Face model id (default: ./weights)")
    p.add_argument("--no-deseasonalize", action="store_true", help="skip the seasonality step")
    p.add_argument("--periods", type=int, nargs="*", help="candidate seasonal periods (default 7 12 24 52)")
    p.add_argument("--gate", type=gate_value, default=None, help="default (0.95), balanced (0.48), a number, or off")
    p.add_argument("--stationarity-only", action="store_true", help="load only the gate and answer only the stationarity question")
    p.add_argument("--events", default="unet", choices=EVENT_SOURCES, help="where the five event types come from (default: unet)")
    p.add_argument("--contextual", action="store_true", help="also look for contextual anomalies (CNN-BiLSTM model)")
    a = p.parse_args()
    x = read_series(a.file, a.column)
    if a.stationarity_only:
        if a.gate == "off":
            p.error("--stationarity-only needs the gate")
        if a.events != "unet" or a.contextual:
            p.error("--stationarity-only reports no events")
        result = StationarityClassifier(a.weights).predict(x, deseasonalize=not a.no_deseasonalize, candidate_periods=a.periods,
                                                           threshold="balanced" if a.gate is None else a.gate)
    else:
        result = Detector(a.weights).predict(x, deseasonalize=not a.no_deseasonalize, candidate_periods=a.periods,
                                             gate_threshold={None: "default", "off": None}.get(a.gate, a.gate),
                                             events=a.events, contextual=a.contextual)
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
