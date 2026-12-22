"""Train the segmentation ensemble and choose its event thresholds on the validation split.

    python scripts/train_unet.py --data <data package>/unet --out <weights directory>

--data is the `unet` folder of the data package: series.npz, records.json, events.json, groups.json and validation_idx.npy.
"""
import argparse
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from tsdetect.labels import EVENT_TYPES
from tsdetect.preprocess import unet_levels
from tsdetect.training.config import update_config
from tsdetect.training.data import LevelSet, Package
from tsdetect.training.thresholds import select_event_thresholds
from tsdetect.training.unet import ensemble, train_unet


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="the unet folder of the data package")
    p.add_argument("--out", required=True, help="directory for the weights and config.json")
    p.add_argument("--models", type=int, default=5, help="ensemble size; the seeds are 0, 1, ...")
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--budget", type=int, default=320_000, help="largest number of points in a training batch")
    p.add_argument("--max-epochs", type=int, default=80)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true", help="single precision only")
    a = p.parse_args()
    t0 = time.time()
    device = torch.device(a.device)
    amp = device.type == "cuda" and not a.no_amp
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    package = Package(a.data)
    levels, multiple = unet_levels(a.depth), 2 ** a.depth

    def level_set(index):
        return LevelSet(package.view(index), levels, multiple, a.budget, [package.events[i] for i in index], package.base[index])
    train, validation = level_set(package.training), level_set(package.validation)
    print("training", train.size, train.summary(), "| validation", validation.size, f"| {round(time.time() - t0)} s", flush=True)
    models, files, epochs = [], [], {}
    for seed in range(a.models):
        model, history = train_unet(train, validation, seed, device, a.depth, a.max_epochs, amp=amp,
                                    log=lambda s: print(s, flush=True))
        files.append(f"unet_{seed}.safetensors")
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(out / files[-1]))
        models.append(model)
        epochs[str(seed)] = len(history)
    peaks, base = ensemble(models, validation, device, amp)
    thresholds, best = select_event_thresholds(peaks, base.argmax(1), package.base[package.validation], package.event_set[package.validation])
    update_config(out, unet={"depth": a.depth, "levels": list(levels), "files": files},
                  event_thresholds=dict(zip(EVENT_TYPES, thresholds)))
    print("epochs", epochs, "| thresholds", dict(zip(EVENT_TYPES, thresholds)), "| validation exact match", best,
          f"| {round(time.time() - t0)} s", flush=True)


if __name__ == "__main__":
    main()
