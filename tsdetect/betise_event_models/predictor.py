"""Read-only CPU/CUDA inference for the six final BeTiSe models."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from .common.model import SingleFeatureCNNBiLSTM
from .common.boundary_model import ShiftBoundaryModel
from .common.boundary_decoder import decode_events, labels_to_events
from .contextual_anomaly.model import Model as ContextualModel
from .events import intervals, remove_short_runs
from .preprocessing import normalize, contextual_preprocess, mean_difference_channels

FEATURES = (
    'point_anomaly', 'collective_anomaly', 'contextual_anomaly',
    'mean_shift', 'variance_shift', 'trend_shift',
)
FORMAT_VERSION = 1

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def build_network(config):
    architecture = config['architecture']
    kwargs = config['model_config']
    if architecture == 'single_feature_cnn_bilstm':
        return SingleFeatureCNNBiLSTM(**kwargs)
    if architecture == 'contextual_3class_cnn_bilstm':
        return ContextualModel()
    if architecture == 'two_head_boundary_cnn_bilstm':
        return ShiftBoundaryModel(**kwargs)
    raise ValueError(f'Unsupported architecture: {architecture}')

class EventModel:
    def __init__(self, feature, *, weights_dir=None, device='cpu'):
        if feature not in FEATURES:
            raise ValueError(f'Unknown feature {feature!r}; choose from {FEATURES}')
        root = Path(weights_dir) if weights_dir is not None else Path(__file__).parent/'weights'
        directory = root/feature
        self.config = json.loads((directory/'config.json').read_text(encoding='utf-8'))
        if self.config['format_version'] != FORMAT_VERSION or self.config['feature'] != feature:
            raise ValueError(f'Wrong model configuration: {directory}')
        self.feature = feature
        self.device = torch.device(device)
        self.network = build_network(self.config)
        filename = self.config['weights_file']
        if filename not in ('model.safetensors', 'model.pt'):
            raise ValueError('Unsupported weights filename')
        path = directory/filename
        if sha256(path) != self.config['weights_sha256']:
            raise ValueError(f'Weights checksum mismatch: {path}')
        if path.suffix == '.safetensors':
            from safetensors.torch import load_file
            state = load_file(str(path), device='cpu')
        else:
            # Exported .pt files contain tensors only, never optimizer/RNG objects.
            state = torch.load(path, map_location='cpu', weights_only=True)
        self.network.load_state_dict(state, strict=True)
        if any(not torch.isfinite(p).all().item() for p in self.network.parameters()):
            raise ValueError(f'Nonfinite weights: {path}')
        self.network.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, values):
        """Predict from a raw, univariate series, in chronological order.

        labels/probabilities are numpy arrays; event coordinates are zero-based.
        Point anomalies: each positive observation is an event.
        Collective/contextual anomalies: half-open intervals [start, end).
        Shifts: discrete change indices, labels are cumulative regime IDs.
        """
        f = self.feature
        if f == 'contextual_anomaly':
            x = contextual_preprocess(values)
        else:
            x = normalize(values)
            if f == 'mean_shift':
                x = mean_difference_channels(x)
        tensor = torch.from_numpy(x).unsqueeze(0).to(self.device)
        if f == 'contextual_anomaly':
            logits = self.network(tensor, [len(x)])[0]
            if logits.shape != (len(x), 3) or not torch.isfinite(logits).all().item():
                raise RuntimeError('Invalid contextual logits')
            probabilities = logits.softmax(-1)[:,1].cpu().numpy()
            raw = (logits.argmax(-1) == 1).cpu().numpy()
            labels = remove_short_runs(raw, self.config['min_run'])
        elif f.endswith('_shift'):
            _, logits = self.network(tensor)
            if logits.shape != (1,len(x),1) or not torch.isfinite(logits).all().item():
                raise RuntimeError('Invalid boundary logits')
            probabilities = logits[0,:,0].sigmoid().cpu().numpy()
            labels = decode_events(probabilities, self.config['threshold'])
        else:
            logits = self.network(tensor)
            if logits.shape != (1,len(x),1) or not torch.isfinite(logits).all().item():
                raise RuntimeError('Invalid anomaly logits')
            probabilities = logits[0,:,0].sigmoid().cpu().numpy()
            labels = (probabilities >= self.config['threshold']).astype(np.int64)

        if f.endswith('_shift'):
            events = labels_to_events(labels).tolist()
            event_type = 'change_indices'
        elif f == 'point_anomaly':
            events = np.flatnonzero(labels).tolist()
            event_type = 'point_indices'
        else:
            events = intervals(labels).tolist()
            event_type = 'half_open_intervals'
        return dict(feature=f, labels=labels.astype(np.int64, copy=False),
                    probabilities=probabilities, present=bool(events),
                    event_count=len(events), event_type=event_type, events=events)

def load_model(feature, *, weights_dir=None, device='cpu'):
    return EventModel(feature, weights_dir=weights_dir, device=device)

class EventModels:
    """Load the desired models once, then predict one or all features."""
    def __init__(self, features=FEATURES, *, weights_dir=None, device='cpu'):
        self.models = {f: load_model(f, weights_dir=weights_dir, device=device)
                       for f in features}

    def predict(self, values):
        return {name: model.predict(values) for name, model in self.models.items()}
