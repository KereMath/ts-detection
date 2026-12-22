"""Training data and training of the stationarity gate."""
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..gate import StationarityGate


def length_class(n):
    """0 short (up to 100 points), 1 medium (below 1,000), 2 long."""
    n = np.asarray(n)
    return np.where(n <= 100, 0, np.where(n < 1000, 1, 2))


def select(package, per_group=2000, seed=4800):
    """How the training set of the gate (`gate/train.npz` of the data package) was drawn from the `unet` folder.

    Negatives: `per_group` series from every group other than the event-free stationary group. Positives: event-free stationary
    series, as many as the negatives in every length class. The folder holds fewer event-free stationary series than that; the
    function returns how many more are needed in each length class (short, medium, long). Those were generated for the gate alone.
    """
    groups, first = np.unique(package.group, return_index=True)
    plain = [int(g) for g, i in zip(groups, first) if package.base[i] == 0 and not package.event_set[i].any()]
    assert len(plain) == 1, "the package must hold exactly one event-free stationary group"
    stationary = plain[0]
    train, group, n = package.training, package.group, package.lengths
    rng = np.random.default_rng(seed)
    negative = np.concatenate([np.sort(rng.choice(rows, min(per_group, len(rows)), replace=False))
                               for g in groups if g != stationary for rows in [train[group[train] == g]]])
    needed = np.bincount(length_class(n[negative]), minlength=3)
    pool = train[group[train] == stationary]
    positive, missing = [], []
    for k in range(3):
        candidates = pool[length_class(n[pool]) == k]
        take = min(int(needed[k]), len(candidates))
        positive.append(np.sort(rng.choice(candidates, take, replace=False)))
        missing.append(int(needed[k]) - take)
    return negative, np.concatenate(positive), missing


def score(models, data, device, amp=True):
    """Mean probability of the gates on a LevelSet, in the order of the set."""
    device = torch.device(device)
    out = np.zeros(data.size, np.float64)
    with torch.no_grad():
        for model in models:
            model.eval()
            for b, rows in data.batches(inference=True):
                x, _, _ = data.get(b, rows, device)
                with torch.autocast(device.type, enabled=amp):
                    logit = model(x)
                out[data.blocks[b]["index"][rows.numpy()]] += torch.sigmoid(logit.float()).cpu().numpy()
    return out / len(models)


def train_gate(train, validation, validation_truth, seed, device, max_epochs=40, patience=6, amp=True, log=print):
    """Train one gate. Loss: binary cross-entropy; Adam, learning rate 1e-3. Early stopping on the validation loss with the
    classes weighted equally (the validation set holds far fewer event-free stationary series than others)."""
    t0 = time.time()
    device = torch.device(device)
    truth = np.asarray(validation_truth, bool)
    positive_weight = float((~truth).sum() / max(1, truth.sum()))
    torch.manual_seed(seed)
    model = StationarityGate().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    generator = torch.Generator().manual_seed(seed)
    best, best_state, bad, history = 1e9, None, 0, []
    for epoch in range(max_epochs):
        model.train()
        for b, rows in train.batches(generator):
            x, _, target = train.get(b, rows, device)
            optimizer.zero_grad()
            with torch.autocast(device.type, enabled=amp):
                logit = model(x)
            scaler.scale(F.binary_cross_entropy_with_logits(logit.float(), target.float())).backward()
            scaler.step(optimizer)
            scaler.update()
        p = np.clip(score([model], validation, device, amp), 1e-7, 1 - 1e-7)
        w = np.where(truth, positive_weight, 1.0)
        value = float(-(w * np.where(truth, np.log(p), np.log(1 - p))).sum() / w.sum())
        history.append(round(value, 5))
        if value < best - 1e-5:
            best, bad = value, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
        log(f"gate seed {seed} epoch {epoch} validation loss {value:.4f} ({round(time.time() - t0)} s)")
    model.load_state_dict(best_state)
    return model, history
