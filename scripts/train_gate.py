"""Train the stationarity gate and choose its two thresholds.

    python scripts/train_gate.py --data <data package>/gate --out <weights directory>

--data is the `gate` folder of the data package: train.npz (equal numbers of event-free stationary series and other series),
validation.npz, threshold_set.npz (event-free stationary series used only to choose the thresholds) and groups.json.

The thresholds need the segmentation ensemble, which must already be in --out.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from tsdetect.metrics import binary, decide, exact
from tsdetect.preprocess import GATE_LEVELS, GATE_MULTIPLE
from tsdetect.training.config import update_config
from tsdetect.training.data import GATE_THRESHOLD_SET, GATE_TRAIN, GATE_VALIDATION, GROUPS, GateFile, LevelSet, group_labels
from tsdetect.training.gate import score, train_gate
from tsdetect.training.thresholds import select_gate_threshold_best, select_gate_threshold_youden
from tsdetect.training.unet import ensemble
from tsdetect.unet import SegmentationUNet


def choose_thresholds(gates, weights, data, budget, device, amp):
    """The two gate thresholds, chosen on the validation set and the threshold set together.
    A series counts as correct when the gate fires on an event-free stationary series, or when it does not fire and the
    segmentation ensemble in `weights` gets the base type and the whole set of event types right."""
    config = json.loads((weights / "config.json").read_text(encoding="utf-8"))
    u, thresholds = config["unet"], [config["event_thresholds"][name] for name in config["event_types"]]
    unets = []
    for name in u["files"]:
        m = SegmentationUNet(u["depth"], u["levels"])
        m.load_state_dict(load_file(str(weights / name)))
        unets.append(m.to(device))
    gate_score, network, stationary = [], [], []
    for name in (GATE_VALIDATION, GATE_THRESHOLD_SET):
        file = GateFile(data / name)
        base_true, events_true = group_labels(data / GROUPS, file.group)
        gate_score.append(score(gates, LevelSet(file, GATE_LEVELS, GATE_MULTIPLE, budget), device, amp))
        peaks, base = ensemble(unets, LevelSet(file, u["levels"], 2 ** u["depth"], budget), device, amp)
        network.append(exact(base.argmax(1), decide(peaks, None, thresholds), base_true, events_true))
        stationary.append(file.label == 1)
    share = float(stationary[0].mean())         # event-free stationary series weigh as much as their share of the validation set
    gate_score, network, stationary = np.concatenate(gate_score), np.concatenate(network), np.concatenate(stationary)
    return {"default": select_gate_threshold_best(gate_score, network, stationary, share),
            "balanced": select_gate_threshold_youden(gate_score, stationary)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="the gate folder of the data package")
    p.add_argument("--out", required=True, help="weights directory; holds the segmentation ensemble")
    p.add_argument("--models", type=int, default=3, help="ensemble size; the seeds are 0, 1, ...")
    p.add_argument("--budget", type=int, default=320_000, help="largest number of points in a training batch")
    p.add_argument("--max-epochs", type=int, default=40)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true", help="single precision only")
    a = p.parse_args()
    t0 = time.time()
    device = torch.device(a.device)
    amp = device.type == "cuda" and not a.no_amp
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train_file, validation_file = GateFile(data / GATE_TRAIN), GateFile(data / GATE_VALIDATION)
    train = LevelSet(train_file, GATE_LEVELS, GATE_MULTIPLE, a.budget, target=train_file.label)
    validation = LevelSet(validation_file, GATE_LEVELS, GATE_MULTIPLE, a.budget)
    truth = validation_file.label == 1
    print("gate training", train.size, f"(event-free stationary {int(train_file.label.sum())})", train.summary(),
          "| validation", validation.size, f"| {round(time.time() - t0)} s", flush=True)
    models, files = [], []
    for seed in range(a.models):
        model, _ = train_gate(train, validation, truth, seed, device, a.max_epochs, amp=amp, log=lambda s: print(s, flush=True))
        files.append(f"gate_{seed}.safetensors")
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(out / files[-1]))
        models.append(model)
    config = update_config(out, gate={"levels": list(GATE_LEVELS), "multiple": GATE_MULTIPLE, "files": files})
    print("gate on validation at 0.5:", binary(truth, score(models, validation, device, amp), 0.5), flush=True)
    if "unet" not in config:
        print("no segmentation ensemble in", out, "- gate thresholds not chosen")
        return
    chosen = choose_thresholds(models, out, data, a.budget, device, amp)
    update_config(out, gate_thresholds=chosen)
    print("gate thresholds", chosen, f"| {round(time.time() - t0)} s", flush=True)


if __name__ == "__main__":
    main()
