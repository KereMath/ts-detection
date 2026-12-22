"""Describe one series from a text file with one value per line (or one comma-separated line).

    python scripts/predict.py series.csv
"""
import argparse
import json

import numpy as np

from tsdetect import Detector


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--weights", default=None, help="weights directory or Hugging Face model id (default: ./weights)")
    p.add_argument("--no-deseasonalize", action="store_true", help="skip the seasonality step")
    p.add_argument("--periods", type=int, nargs="*", help="candidate seasonal periods (default 7 12 24 52)")
    p.add_argument("--gate", default="default", help="default, balanced, a number, or off")
    a = p.parse_args()
    x = np.loadtxt(a.file, delimiter=",").ravel()
    gate = None if a.gate == "off" else (a.gate if a.gate in ("default", "balanced") else float(a.gate))
    result = Detector(a.weights).predict(x, deseasonalize=not a.no_deseasonalize, candidate_periods=a.periods, gate_threshold=gate)
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
