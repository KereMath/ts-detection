"""Training of the segmentation network and its ensemble outputs."""
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..detector import regions
from ..labels import BASE_TYPES, EVENT_TYPES
from ..unet import LevelBatchNorm1d, SegmentationUNet


def forward(model, x, amp):
    """Forward pass under mixed precision. A batch whose output is not finite in half precision is computed again in single precision.
    Returns event logits, base logits and whether the batch was recomputed."""
    with torch.autocast(x.device.type, enabled=amp):
        events, base = model(x)
    if amp and not (bool(torch.isfinite(events).all()) and bool(torch.isfinite(base).all())):
        events, base = model(x)
        return events.float(), base.float(), True
    return events.float(), base.float(), False


def recalibrate(model, train, generator, amp, device, batches_per_level=40):
    """Estimate the running statistics of every padding level again, with the weights fixed.

    The statistics are reset and re-estimated as a cumulative average over at most `batches_per_level` training batches of each
    level. A batch that is not finite in half precision is repeated in single precision, and skipped if it still fails, with the
    statistics of its level restored. A level without training series takes the statistics of the nearest level that has some.
    """
    norms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    for m in norms:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    used, repeated, skipped = {}, 0, 0

    def finite(events, base, active):
        total = events.float().sum() + base.float().sum()
        for m in active:
            total = total + m.running_mean.sum() + m.running_var.sum()
        return bool(torch.isfinite(total))

    def restore(active, saved):
        for m, (mean, var, count) in zip(active, saved):
            m.running_mean.copy_(mean)
            m.running_var.copy_(var)
            m.num_batches_tracked.copy_(count)

    with torch.no_grad():
        for b, rows in train.batches(generator):
            if used.get(b, 0) >= batches_per_level:
                continue
            x, _, _ = train.get(b, rows, device)
            model.set_level(x.shape[-1])
            active = [m.active() for m in model.norms()]
            saved = [(m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone()) for m in active]
            with torch.autocast(device.type, enabled=amp):
                events, base = model(x)
            if not finite(events, base, active):
                restore(active, saved)
                ok = False
                if amp:
                    events, base = model(x)
                    ok = finite(events, base, active)
                    if not ok:
                        restore(active, saved)
                repeated, skipped = repeated + int(ok), skipped + int(not ok)
                if not ok:
                    continue
            used[b] = used.get(b, 0) + 1
    for m in norms:
        m.momentum = 0.1
    for norm in (m for m in model.modules() if isinstance(m, LevelBatchNorm1d)):
        filled = [s for s in norm.levels if int(norm.stats[str(s)].num_batches_tracked) > 0]
        for s in norm.levels:
            if s not in filled and filled:
                source = norm.stats[str(min(filled, key=lambda d: abs(d - s)))]
                norm.stats[str(s)].running_mean.copy_(source.running_mean)
                norm.stats[str(s)].running_var.copy_(source.running_var)
    model.eval()
    return repeated, skipped


def train_unet(train, validation, seed, device, depth=8, max_epochs=80, patience=10, amp=True, log=print):
    """Train one network. Loss: cross-entropy of the base type + weighted binary cross-entropy of the five event types over the
    observed time steps. Adam, learning rate 1e-3. Before every validation pass the statistics of all padding levels are estimated
    again. Training stops when the validation loss has not improved for `patience` epochs; the best epoch is kept."""
    t0 = time.time()
    device = torch.device(device)
    torch.manual_seed(seed)
    rate = train.positive_rate()
    weight = torch.clamp((1 - rate) / rate.clamp(min=1e-6), max=50).to(device)
    model = SegmentationUNet(depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    def loss(x, y, base_target):
        events, base, _ = forward(model, x, amp)
        mask = x[:, 1:2]
        bce = F.binary_cross_entropy_with_logits(events, y, pos_weight=weight.view(1, -1, 1), reduction="none")
        return F.cross_entropy(base, base_target) + (bce * mask).sum() / (mask.sum() * len(EVENT_TYPES))

    best, best_state, bad, history = 1e9, None, 0, []
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(max_epochs):
        model.train()
        for b, rows in train.batches(generator):
            optimizer.zero_grad()
            value = loss(*train.get(b, rows, device))
            if not bool(torch.isfinite(value)):      # a loss that is not finite must not reach the weights
                continue
            scaler.scale(value).backward()
            scaler.step(optimizer)
            scaler.update()
        recalibrate(model, train, torch.Generator().manual_seed(1_000_003 * (seed + 1) + epoch), amp, device)
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for b, rows in validation.batches(inference=True):
                total += loss(*validation.get(b, rows, device)).item() * len(rows)
                count += len(rows)
        value = total / count
        if not np.isfinite(value):
            if best_state is None:
                raise RuntimeError(f"seed {seed}: the validation loss is not finite in the first epoch; try amp=False")
            log(f"seed {seed} epoch {epoch}: validation loss not finite, training stopped")
            break
        history.append(round(value, 5))
        if value < best - 1e-5:
            best, bad = value, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
        log(f"seed {seed} epoch {epoch} validation loss {value:.4f} ({round(time.time() - t0)} s)")
    model.load_state_dict(best_state)
    return model, history


def ensemble(models, data, device, amp=True, thresholds=None):
    """Ensemble outputs on a LevelSet, in the order of the set. The probabilities of the networks are averaged at every time
    step; `peaks` (N, 5) is the highest averaged probability of each event type in the series, `base` (N, 4) the averaged base
    probabilities. With the event `thresholds`, the detected events of every series (a list of Event) are returned as well."""
    device = torch.device(device)
    for model in models:
        model.eval()
    peaks = np.zeros((data.size, len(EVENT_TYPES)), np.float32)
    base = np.zeros((data.size, len(BASE_TYPES)), np.float32)
    found = [None] * data.size
    with torch.no_grad():
        for b, rows in data.batches(inference=True):
            x, _, _ = data.get(b, rows, device)
            p, q = 0.0, 0.0
            for model in models:
                events, base_logits, _ = forward(model, x, amp)
                p = p + torch.sigmoid(events) * x[:, 1:2]
                q = q + torch.softmax(base_logits, 1)
            index = data.blocks[b]["index"][rows.numpy()]
            p = p / len(models)
            peaks[index] = p.amax(-1).cpu().numpy()
            base[index] = (q / len(models)).cpu().numpy()
            if thresholds is not None:
                for i, row, n in zip(index, p.cpu().numpy(), data.blocks[b]["n"][rows].tolist()):
                    found[i] = regions(row[:, :n], thresholds)
    return (peaks, base) if thresholds is None else (peaks, base, found)
