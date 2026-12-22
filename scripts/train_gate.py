"""Train the stationarity gate and choose its two thresholds.

    python scripts/train_gate.py --data <data package> --stationary <more.npz> --out <weights directory>

The gate is trained on equal numbers of event-free stationary series and other series. The data package holds 10,000 event-free
stationary series, fewer than needed, so more of them are read from --stationary: an .npz file with `values` (all series end to
end, as generated) and `lengths`. --threshold-set is a second file of that form whose series take part only in the choice of the
thresholds. The thresholds need the segmentation ensemble, which must already be in --out.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from tsdetect.metrics import binary, decide, exact
from tsdetect.preprocess import GATE_LEVELS, GATE_MULTIPLE, znorm
from tsdetect.training.config import update_config
from tsdetect.training.data import LevelSet, Package, load_series
from tsdetect.training.gate import length_class, score, select, train_gate
from tsdetect.training.thresholds import select_gate_threshold_best, select_gate_threshold_youden
from tsdetect.training.unet import ensemble
from tsdetect.unet import SegmentationUNet


def raw_series(path):
    z = np.load(path)
    values, lengths = z["values"], z["lengths"].astype(np.int64)
    end = np.cumsum(lengths)
    return [values[e - n:e].astype(np.float64) for e, n in zip(end, lengths)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="directory of the training data package")
    p.add_argument("--out", required=True, help="weights directory; holds the segmentation ensemble")
    p.add_argument("--stationary", help=".npz with more event-free stationary series for training")
    p.add_argument("--threshold-set", help=".npz with event-free stationary series used only to choose the thresholds")
    p.add_argument("--models", type=int, default=3)
    p.add_argument("--per-group", type=int, default=2000, help="series taken from every other group")
    p.add_argument("--budget", type=int, default=320_000)
    p.add_argument("--max-epochs", type=int, default=40)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    device = torch.device(a.device)
    amp = device.type == "cuda" and not a.no_amp
    out = Path(a.out)
    package = Package(a.data)
    negative, positive, missing = select(package, a.per_group)
    series = [package.series(int(i)) for i in negative] + [package.series(int(i)) for i in positive]
    label = [0] * len(negative) + [1] * len(positive)
    if sum(missing):
        if not a.stationary:
            raise SystemExit(f"more event-free stationary series are needed (short, medium, long): {missing}; pass --stationary")
        extra = raw_series(a.stationary)
        chosen = {np.round(np.asarray(package.values[package.start[i]:package.end[i]], float), 6).tobytes() for i in positive}
        classes = length_class([len(x) for x in extra])
        for k in range(3):
            take = [x for x, c in zip(extra, classes) if c == k and np.round(x, 6).tobytes() not in chosen][:missing[k]]
            if len(take) < missing[k]:
                raise SystemExit(f"--stationary holds {len(take)} usable series of length class {k}; {missing[k]} are needed")
            series += [znorm(x) for x in take]
            label += [1] * len(take)
    label = np.array(label, np.int64)
    train = LevelSet(series, GATE_LEVELS, GATE_MULTIPLE, a.budget, target=label)
    del series
    val = package.validation
    truth = (package.base[val] == 0) & ~package.event_set[val].any(1)
    validation = LevelSet(package.view(val), GATE_LEVELS, GATE_MULTIPLE, a.budget)
    print("gate training", train.size, f"(event-free stationary {int(label.sum())})", train.summary(), "| validation", validation.size,
          f"| {round(time.time() - t0)} s", flush=True)
    models, files = [], []
    for seed in range(a.models):
        model, _ = train_gate(train, validation, truth, seed, device, a.max_epochs, amp=amp, log=lambda s: print(s, flush=True))
        files.append(f"gate_{seed}.safetensors")
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(out / files[-1]))
        models.append(model)
    config = update_config(out, gate={"levels": list(GATE_LEVELS), "multiple": GATE_MULTIPLE, "files": files})

    # Thresholds: validation split, plus the threshold set if there is one.
    gate_score = score(models, validation, device, amp)
    print("gate on validation at 0.5:", binary(truth, gate_score, 0.5), flush=True)
    if "unet" not in config:
        print("no segmentation ensemble in", out, "- gate thresholds not chosen")
        return
    u, thresholds = config["unet"], [config["event_thresholds"][name] for name in config["event_types"]]
    unets = []
    for name in u["files"]:
        m = SegmentationUNet(u["depth"], u["levels"])
        m.load_state_dict(load_file(str(out / name)))
        unets.append(m.to(device))

    def network_exact(data, base_true, events_true):
        peaks, base = ensemble(unets, data, device, amp)
        return exact(base.argmax(1), decide(peaks, None, thresholds), base_true, events_true)
    network = network_exact(LevelSet(package.view(val), u["levels"], 2 ** u["depth"], a.budget), package.base[val], package.event_set[val])
    stationary = truth
    if a.threshold_set:
        more = load_series(a.threshold_set)
        gate_score = np.r_[gate_score, score(models, LevelSet(more, GATE_LEVELS, GATE_MULTIPLE, a.budget), device, amp)]
        network = np.r_[network, network_exact(LevelSet(more, u["levels"], 2 ** u["depth"], a.budget),
                                               np.zeros(len(more), np.int64), np.zeros((len(more), len(thresholds)), bool))]
        stationary = np.r_[truth, np.ones(len(more), bool)]
    chosen = {"default": select_gate_threshold_best(gate_score, network, stationary, float(truth.mean())),
              "balanced": select_gate_threshold_youden(gate_score, stationary)}
    update_config(out, gate_thresholds=chosen)
    print("gate thresholds", chosen, f"| {round(time.time() - t0)} s", flush=True)


if __name__ == "__main__":
    main()
