"""Training data: the data package, the targets at every time step and batches of one padding level."""
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import torch

from ..labels import BASE_TYPES, EVENT_TYPES
from ..preprocess import pad_length, znorm

# File names of the training data package (see the README, "Training data").
SERIES, RECORDS, EVENTS, GROUPS, VALIDATION = ("egitim_h_SON.npz", "egitim_h_SON.json", "olaylar_egitim_h_SON.json",
                                               "gruplar.json", "dogrulama_idx.npy")


def open_npz_array(path, name):
    """Memory-map one array of an uncompressed .npz file, so that the file is not read into memory."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(name + ".npy")
        if info.compress_type != zipfile.ZIP_STORED:
            return np.load(path)[name]
        with z.open(info) as f:
            version = np.lib.format.read_magic(f)
            read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            shape, _, dtype = read(f)
            header = f.tell()
    with open(path, "rb") as f:
        f.seek(info.header_offset + 26)
        name_length, extra_length = struct.unpack("<HH", f.read(4))
    return np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=info.header_offset + 30 + name_length + extra_length + header)


class Package:
    """The training data package: series, labels, event locations and the validation split."""

    def __init__(self, root):
        root = Path(root)
        self.lengths = np.load(root / SERIES)["lengths"].astype(np.int64)
        self.values = open_npz_array(root / SERIES, "values")
        self.end = np.cumsum(self.lengths)
        self.start = self.end - self.lengths
        groups = json.loads((root / GROUPS).read_text(encoding="utf-8"))
        self.group = np.array([record["grup"] for record in json.loads((root / RECORDS).read_text(encoding="utf-8"))], np.int64)
        self.events = json.loads((root / EVENTS).read_text(encoding="utf-8"))
        assert len(self.group) == len(self.events) == len(self.lengths)
        self.base = np.array([BASE_TYPES.index(groups[str(g)]["taban"]) for g in self.group], np.int64)
        present = {int(g): [name in v["tipler"] for name in EVENT_TYPES] for g, v in groups.items()}
        self.event_set = np.array([present[int(g)] for g in self.group], bool)
        self.validation = np.load(root / VALIDATION).astype(np.int64)
        self.training = np.setdiff1d(np.arange(len(self.lengths)), self.validation)

    def __len__(self):
        return len(self.lengths)

    def series(self, i):
        """Series i, standardized."""
        return znorm(np.asarray(self.values[self.start[i]:self.end[i]], dtype=np.float64))

    def view(self, index):
        return SeriesView(self, index)


class SeriesView:
    """A subset of a package that standardizes its series when they are read."""

    def __init__(self, package, index):
        self.package, self.index = package, np.asarray(index, np.int64)
        self.lengths = package.lengths[self.index]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        return self.package.series(int(self.index[i]))


def load_series(path):
    """An .npz file with `values` (all series end to end) and `lengths` -> list of standardized series."""
    z = np.load(path)
    values, lengths = z["values"], z["lengths"].astype(np.int64)
    end = np.cumsum(lengths)
    return [znorm(values[e - n:e].astype(np.float64)) for e, n in zip(end, lengths)]


def point_targets(events, n):
    """Events [type, start, end] -> targets (5, n). An anomaly marks its own time steps [start, end);
    a shift marks the band of half-width max(2, round(0.02 n)) around its break point `start`."""
    y = np.zeros((len(EVENT_TYPES), n), dtype=np.float32)
    r = max(2, int(round(0.02 * n)))
    for name, a, b in events:
        j = EVENT_TYPES.index(name)
        if name in ("point_anomaly", "collective_anomaly"):
            y[j, a:b] = 1
        else:
            y[j, max(0, a - r):min(n, a + r)] = 1
    return y


class LevelSet:
    """Series of different lengths, grouped by padding level. Every level is one dense array in main memory;
    a batch always comes from one level and is moved to the device when it is used.

    series  standardized series (a list or a SeriesView)
    events  per series, the list of events [type, start, end] (segmentation targets)
    target  per series, one integer (base type index, or the label of the stationarity gate)
    budget  largest number of points (series x padded length) in a training batch
    """

    def __init__(self, series, levels, multiple, budget, events=None, target=None):
        self.size = len(series)
        self.lengths = np.asarray(series.lengths if hasattr(series, "lengths") else [len(s) for s in series], np.int64)
        self.budget = int(budget)
        pad = np.array([pad_length(int(n), levels, multiple) for n in self.lengths])
        self.blocks = []
        for p in np.unique(pad):
            index = np.flatnonzero(pad == p)
            x = np.zeros((len(index), int(p)), np.float32)
            for r, i in enumerate(index):
                x[r, :self.lengths[i]] = series[int(i)]
            self.blocks.append({"pad": int(p), "index": index, "x": torch.from_numpy(x), "n": torch.from_numpy(self.lengths[index]),
                                "events": None if events is None else [events[int(i)] for i in index],
                                "target": None if target is None else torch.as_tensor(np.asarray(target)[index], dtype=torch.long)})

    def batch_size(self, pad, inference=False):
        """64 series (256 without gradients), fewer when the point budget is reached; at least 4."""
        return max(4, min(256 if inference else 64, (4 if inference else 1) * self.budget // pad))

    def batches(self, generator=None, inference=False):
        """List of (level number, rows). With a generator, the rows of a level and the order of all batches are shuffled."""
        out = []
        for b, block in enumerate(self.blocks):
            m, size = len(block["index"]), self.batch_size(block["pad"], inference)
            order = torch.randperm(m, generator=generator) if generator is not None else torch.arange(m)
            out += [(b, order[i:i + size]) for i in range(0, m, size)]
        if generator is not None:
            out = [out[i] for i in torch.randperm(len(out), generator=generator).tolist()]
        return out

    def get(self, b, rows, device):
        """Batch on the device: x (B, 2, pad) with series and mask, targets (B, 5, pad) or None, target (B,) or None."""
        block = self.blocks[b]
        values = block["x"][rows].to(device)
        n = block["n"][rows]
        mask = (torch.arange(block["pad"], device=device)[None, :] < n.to(device)[:, None]).float()
        y = None
        if block["events"] is not None:
            y = np.zeros((len(rows), len(EVENT_TYPES), block["pad"]), np.float32)
            for k, (r, m) in enumerate(zip(rows.tolist(), n.tolist())):
                y[k, :, :m] = point_targets(block["events"][r], m)
            y = torch.from_numpy(y).to(device)
        target = block["target"][rows].to(device) if block["target"] is not None else None
        return torch.stack([values, mask], 1), y, target

    def positive_rate(self):
        """Share of the time steps that carry each event type (5,)."""
        positive = np.zeros(len(EVENT_TYPES), np.float64)
        for block in self.blocks:
            for events, n in zip(block["events"], block["n"].tolist()):
                if events:
                    positive += point_targets(events, n).sum(1)
        return torch.tensor(positive / float(self.lengths.sum()), dtype=torch.float32)

    def summary(self):
        return {str(block["pad"]): int(len(block["index"])) for block in self.blocks}
