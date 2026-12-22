"""Series-level measures of a weights directory on a labelled set in the format of the `unet` folder of the data package.

    python scripts/evaluate.py --data <data package>/unet --weights weights --split validation
"""
import argparse
import json

import numpy as np
import torch
from safetensors.torch import load_file

from tsdetect.detector import resolve_weights
from tsdetect.gate import StationarityGate
from tsdetect.metrics import binary, decide, report
from tsdetect.training.data import LevelSet, Package
from tsdetect.training.gate import score
from tsdetect.training.unet import ensemble
from tsdetect.unet import SegmentationUNet


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="a folder in the format of the unet folder of the data package")
    p.add_argument("--weights", default=None, help="weights directory or Hugging Face model id (default: ./weights)")
    p.add_argument("--split", default="validation", choices=("validation", "training", "all"))
    p.add_argument("--budget", type=int, default=320_000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    device = torch.device(a.device)
    amp = device.type == "cuda"
    directory = resolve_weights(a.weights)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    package = Package(a.data)
    index = {"validation": package.validation, "training": package.training, "all": np.arange(len(package))}[a.split]
    base_true, events_true = package.base[index], package.event_set[index]
    u, g = config["unet"], config.get("gate")
    unets = []
    for name in u["files"]:
        m = SegmentationUNet(u["depth"], u["levels"])
        m.load_state_dict(load_file(str(directory / name)))
        unets.append(m.to(device))
    peaks, base = ensemble(unets, LevelSet(package.view(index), u["levels"], 2 ** u["depth"], a.budget), device, amp)
    thresholds = [config["event_thresholds"][name] for name in config["event_types"]]
    pred_base, pred_events = base.argmax(1), decide(peaks, None, thresholds)
    out = {"split": a.split, "network": report(pred_base, pred_events, base_true, events_true)}
    if g:
        gates = []
        for name in g["files"]:
            m = StationarityGate()
            m.load_state_dict(load_file(str(directory / name)))
            gates.append(m.to(device))
        gate_score = score(gates, LevelSet(package.view(index), g["levels"], g["multiple"], a.budget), device, amp)
        stationary = (base_true == 0) & ~events_true.any(1)
        for name, t in config["gate_thresholds"].items():
            fire = gate_score >= t
            out[f"gate_{name}"] = {"gate_alone": binary(stationary, gate_score, t),
                                   "network_with_gate": report(np.where(fire, 0, pred_base), pred_events & ~fire[:, None], base_true, events_true)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
