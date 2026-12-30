---
tags:
  - time-series
  - anomaly-detection
  - change-point-detection
  - stationarity
  - pytorch
  - safetensors
---

# ts-detection

Describes a univariate time series: its base type, the events in it, where each event is, and whether the series is stationary.

| | |
|---|---|
| Base types | `stationary`, `deterministic_trend`, `stochastic_trend`, `volatility` |
| Event types | `point_anomaly`, `collective_anomaly`, `mean_shift`, `variance_shift`, `trend_shift`, and optionally `contextual_anomaly` |
| Input | one series of 50 to 10,000 points, any scale |

Code, training scripts and tests: https://github.com/KereMath/ts-detection

Python package: https://pypi.org/project/tsdetect/

Demo page, to try the detector in the browser: https://www.ts-detect.com

## Two sets of models

This repository holds two sets of trained models. The first is the complete system. The second can take over its event part, or add contextual anomalies to it.

| | Segmentation network and gate (default) | CNN–BiLSTM event models (by Pınar Cemre Yazıcı) |
|---|---|---|
| Networks | one 8-level 1D U-Net for all event types and the base type, ensemble of 5; an InceptionTime stationarity gate, ensemble of 3 | six independent CNN–BiLSTM networks, one per event type |
| Gives | the base type, the five event types, the stationarity decision | the five event types and `contextual_anomaly`; no base type |
| An event is | a region of time steps, with a location | a time step, an interval or a change point |
| Reads | the series after the seasonality step | the series as given |
| Size | 15.6 M parameters per U-Net, 320 MB in all | 32,000 to 94,000 parameters per network, 1.9 MB in all |
| Files | `unet_*.safetensors`, `gate_*.safetensors`, `config.json` | `betise_event_models/` |
| Use | `detector.predict(x)` | `detector.predict(x, events="cnn_bilstm")`; `detector.predict(x, contextual=True)` adds contextual anomalies to either |
| Results | the tables under Results | reported by their author in `betise_event_models/README.md` |

With `events="cnn_bilstm"` only the events change: the base type, the gate and the seasonal periods still come from the default system. The two sets of results come from different test sets and measures and cannot be compared.

## Files

One model repository holds the whole system. `Detector` downloads all of it (320 MB); `StationarityClassifier` downloads only the gate (5 MB).

| File | Content |
|---|---|
| `unet_0.safetensors` … `unet_4.safetensors` | segmentation ensemble: five 8-level 1D U-Nets, 15.6 M parameters each |
| `gate_0.safetensors` … `gate_2.safetensors` | stationarity gate: three InceptionTime classifiers, 0.4 M parameters each |
| `config.json` | labels, padding levels, the threshold of each event type, the two gate thresholds |
| `betise_event_models/` | the six CNN–BiLSTM event models, with the README of their author |

The six CNN–BiLSTM event models are also archived on Zenodo (`ts-detection-event-models.zip`): https://doi.org/10.5281/zenodo.25627752

## Use

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KereMath/ts-detection/blob/main/notebooks/quickstart.ipynb) A notebook that runs in the browser: one series, several series, your own CSV file.

```bash
pip install tsdetect
```

```python
import numpy as np
from tsdetect import Detector

detector = Detector.from_pretrained("<this repository's id>")
result = detector.predict(np.loadtxt("series.csv"))

result.stationary        # False
result.base              # 'stochastic_trend'
result.seasonal_periods  # [24]
result.events            # [Event(type='collective_anomaly', start=60, end=85, location=60, score=0.9999)]
```

The gate alone, when only the stationarity answer is needed:

```python
from tsdetect import StationarityClassifier

gate = StationarityClassifier.from_pretrained("<this repository's id>")
answer = gate.predict(np.loadtxt("series.csv"))
answer.stationary, answer.score
```

The CNN–BiLSTM event models (their weights also come with the code package):

```python
x = np.loadtxt("series.csv")
result = detector.predict(x, events="cnn_bilstm")   # the five event types from the CNN–BiLSTM models
result = detector.predict(x, contextual=True)       # the default system, plus contextual anomalies
```

## How it decides

1. **Seasonality extraction** finds seasonal periods (candidates 7, 12, 24, 52 unless others are given) and removes the seasonal component. This step is the BeTiSe seasonality pipeline by Pınar Cemre Yazıcı; it has no trained weights.
2. The series is standardized with its own mean and standard deviation and zero-padded with a validity mask.
3. The **segmentation ensemble** gives, at every time step, the probability of each event type, and for the series the probability of each base type.
4. The **stationarity gate** gives the probability that the series is stationary and event-free.
5. If the gate score reaches its threshold, the answer is "stationary, no events". Otherwise the base type is the most probable one, and an event is reported wherever its probability reaches the threshold of its type.
6. With `events="cnn_bilstm"` the events of step 5 come instead from the CNN–BiLSTM event models, which read the series as given and apply their own preprocessing. With `contextual=True` the contextual anomalies they find are added.

Both gate thresholds are in `config.json`, and `predict` takes either of them, a number, or `None` for no gate:

| `gate_threshold` | Use | Exact match, seen combinations | Stationarity F1, balanced set |
|---|---|---|---|
| `"default"` (0.95) | describing the series | 0.790 | 0.921 |
| `"balanced"` (0.48) | only the stationarity answer | 0.781 | 0.971 |
| `None` | no gate | 0.790 | 0.876 |

The gate alone reaches F1 0.970 at 0.48.

## Results

Synthetic benchmark generated with BeTiSe. Training used 45 combinations of a base type with at most two event types; unseen combinations carry three to five. Exact match: base type and the whole set of event types correct.

| Test set | Series | Exact match | Base accuracy |
|---|---|---|---|
| Seen combinations | 22,500 | 0.790 | 0.941 |
| Unseen combinations | 5,394 | 0.730 | 0.969 |
| Seen combinations, fresh | 22,500 | 0.789 | |
| Unseen combinations, fresh | 5,397 | 0.742 | |

The network was chosen with the first unseen set after its results were seen; the fresh sets were used once and entered no choice.

Stationarity decision on 22,000 event-free stationary series and 22,000 other series: F1 0.971 with the gate at 0.48 and 0.921 at 0.95, against 0.830 for the best rule built from ADF and KPSS.

Seasonal series (not seen in training), exact match without → with the seasonality step: 0.49 → 0.81 for one seasonal period, 0.49 → 0.84 for two.

`scripts/reproduce.py` in the code repository computes these numbers from the test data package.

## Training data

449,999 synthetic series in 45 groups, generated with [BeTiSe](https://github.com/ismailguzel/betise); 2,700 are the validation set. The gate was trained on 176,000 series, half of them event-free stationary.

## Limitations

- Trained on synthetic data from one generator, on series of 50 to 10,000 points. Series longer than 10,000 points run but were not tested.
- The segmentation networks detect only the five event types above. Contextual anomalies are found only by the optional model in `betise_event_models/`.
- Short series are hard: exact match is 0.59 on series of 50 to 100 points.
- 14% of the event-free series of the seen test set received at least one event.
- Shifts are located within a few points, not at the exact point.
- The seasonality step looks only for its candidate periods and can report a period that is not there.
- One variable at a time.

## Reference

M.S. thesis *Classification of Time Series Data Based on Statistical Properties Using Machine Learning Models*, Kerem Recep Gür, Middle East Technical University, Department of Computer Engineering.

Gür, K., Yazıcı, P., Erkaya, P., Türkmen, Y., Baytak, B., Güzel, İ., Karagöz, P., Yozgatlıgil, C. (2026). BeTiSe: A Comprehensive Benchmark Dataset for Univariate Time Series Stationarity and Structural Analysis. *Computer Sciences & Mathematics Forum*, 16(1), 24. https://doi.org/10.3390/cmsf2026016024
