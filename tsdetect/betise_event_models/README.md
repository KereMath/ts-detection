# BeTiSe — final independent event-localization models

This is a standalone, inference-only module for the six final CNN–BiLSTM models.
It needs neither the original BeTiSe generator nor datasets, labels, training
scripts, CUDA, W&B, or optimizer state. The three shift models are the final
two-head boundary-supervised models, not the earlier ordinal-only baselines.

## Install locally

From this directory, create/activate a Python environment and run:

```powershell
python -m pip install .
```

If the exported weights are `.safetensors`, use
`python -m pip install ".[safetensors]"`. See
`src/betise_event_models/weights/manifest.json` for the export format,
source-checkpoint checksums and dependency versions. GPU support is optional.

## Inference

```python
import numpy as np
from betise_event_models import load_model, EventModels

series = np.r_[np.zeros(150), np.ones(150)]  # example raw series
model = load_model("mean_shift", device="cpu")
result = model.predict(series)
print(result["events"], result["present"])
# Run all six models on the same original series:
all_models = EventModels(device="cpu")
results = all_models.predict(series)
```

Supply a finite one-dimensional univariate series in chronological order.
Do not normalize or deseasonalize manually: the package applies the exact
model-specific input transformations. No labels or metadata are needed.
The network is bidirectional and uses the full series, not streaming inference.
Models were assessed on medium and long synthetic series (200–500 and
1000–5000 observations); results outside these ranges or on real-world
series are not established by those benchmarks. Do not interpret absence of
all six events as proof of stationarity.

| Feature | Input | Inference decision |
|---|---|---|
| point_anomaly | Standardized original | Sigmoid ≥ 0.5 |
| collective_anomaly | Standardized original | Sigmoid ≥ 0.5 |
| contextual_anomaly | Original + deterministic-seasonal residual | Class 1 argmax; remove runs shorter than 10 observations |
| mean_shift | Normalized original + signed adjacent mean contrasts (8, 32, 128) | Boundary peaks ≥ 0.98; 10% dwell |
| variance_shift | Standardized original | Boundary peaks ≥ 0.90; 10% dwell |
| trend_shift | Standardized original | Boundary peaks ≥ 0.80; 10% dwell |

All coordinates are zero-based. The result is a dictionary:
- `labels`: length-T integer array (binary anomaly mask or cumulative regime IDs for shifts).
- `probabilities`: length-T array of per-observation anomaly score (class-1 softmax
  for contextual anomalies) or boundary sigmoid score for shifts. These are not
  calibrated confidence estimates, and postprocessing may remove candidates.
- `events`: a list of point indices, half-open [start, end) intervals for
  collective/contextual anomalies, or structural change indices.
- `event_type`, `present`, `event_count`, `feature`: explicit metadata.
The contextual model internally has three classes but its final output is
only the contextual target; the standalone collective model is authoritative
for that target.

## Integrating with another Python package

Either keep this package as an installable dependency or copy the entire
`src/betise_event_models/` directory into the friend's source tree
without flattening its subpackages. Preserve all weight/config files.
If the friend builds a wheel containing this code, ensure the JSON and
weight files are included in package data (see pyproject.toml).
Alternatively host the weights on Hugging Face Hub and use an explicit
`weights_dir` argument.

## Hugging Face Hub

Create a model repository under the team's account and upload the **contents
of this exported directory** (README, pyproject, src, etc.) unchanged. Do not
upload the original training checkpoints or datasets. A Hub repository stores
the custom model code and weights; these networks are not Transformers
AutoModel-compatible. To use an uploaded repo, install this package and
optionally install huggingface_hub, then:

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from betise_event_models import EventModels

root = Path(snapshot_download(repo_id="YOUR_ORG/YOUR_MODEL_REPO"))
models = EventModels(weights_dir=root/"src/betise_event_models/weights")
```

Coordinate access, authorship and the project-approved license with the
team before making the model repository public. No license is assumed here.

## Evaluation provenance

The exporter selects only the checkpoints used in the completed standard
and five-way evaluations. It verifies their SHA-256 values and validation
selection, strips optimizer/RNG/training histories, and compares the
portable implementation's decoded predictions on fixed synthetic series
with the original inference code on CPU. The export smoke report is saved
in the manifest; this is a portability check, not a new test-set evaluation.

### Reported held-out results

Standard (4,800 series per feature) and five-way (1,200 per feature) are
separate synthetic test suites. Point F1 for shift models uses ordinal regime
labels, unlike binary anomaly masks. Event ±5 F1 is location matching within
5 observations; for interval anomalies both endpoints must match. These
are the original evaluation results, not new deployment benchmarks.

| Feature | Standard point F1 | Standard series F1 | Standard ±5 event F1 | Five-way point F1 | Five-way series F1 | Five-way ±5 event F1 |
|---|---:|---:|---:|---:|---:|---:|
| point_anomaly | 0.8762 | 0.8966 | 0.8762 | 0.9507 | 0.9567 | 0.9507 |
| collective_anomaly | 0.9484 | 0.9384 | 0.7126 | 0.9167 | 0.8946 | 0.6624 |
| contextual_anomaly | 0.7895 | 0.8743 | 0.8006 | 0.5834 | 0.6781 | 0.5539 |
| mean_shift | 0.8579 | 0.8679 | 0.8005 | 0.7678 | 0.7551 | 0.6862 |
| variance_shift | 0.8613 | 0.9366 | 0.8039 | 0.9055 | 0.9631 | 0.7934 |
| trend_shift | 0.6905 | 0.8190 | 0.5308 | 0.6852 | 0.7637 | 0.4700 |
