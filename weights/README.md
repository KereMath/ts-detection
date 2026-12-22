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
| Event types | `point_anomaly`, `collective_anomaly`, `mean_shift`, `variance_shift`, `trend_shift` |
| Input | one series of 50 to 10,000 points, any scale |

Code, training scripts and tests: https://github.com/KereMath/ts-detection

## Files

One model repository holds the whole system. The parts can also be used on their own: `gate_threshold=None` gives the answer of the segmentation ensemble alone, and `result.gate_score` is the score of the gate alone.

| File | Content |
|---|---|
| `unet_0.safetensors` … `unet_4.safetensors` | segmentation ensemble: five 8-level 1D U-Nets, 15.6 M parameters each |
| `gate_0.safetensors` … `gate_2.safetensors` | stationarity gate: three InceptionTime classifiers, 0.4 M parameters each |
| `config.json` | labels, padding levels, the threshold of each event type, the two gate thresholds |

## Use

```bash
pip install git+https://github.com/KereMath/ts-detection.git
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

## How it decides

1. **Seasonality extraction** finds seasonal periods (candidates 7, 12, 24, 52 unless others are given) and removes the seasonal component. This step is the BeTiSe seasonality pipeline by Pınar Cemre Yazıcı; it has no trained weights.
2. The series is standardized with its own mean and standard deviation and zero-padded with a validity mask.
3. The **segmentation ensemble** gives, at every time step, the probability of each event type, and for the series the probability of each base type.
4. The **stationarity gate** gives the probability that the series is stationary and event-free.
5. If the gate score reaches its threshold, the answer is "stationary, no events". Otherwise the base type is the most probable one, and an event is reported wherever its probability reaches the threshold of its type.

Gate thresholds: 0.95 by default (best exact match when event-free stationary series are rare), 0.48 as the balanced choice.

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

## Training data

449,999 synthetic series in 45 groups, generated with the BeTiSe fork `cemre-yazc/betise` at commit `f652c289`; 2,700 are the validation set. The gate was trained on 176,000 series, half of them event-free stationary.

## Limitations

- Trained on synthetic data from one generator, on series of 50 to 10,000 points. Series longer than 10,000 points run but were not tested.
- Only the five event types above are detected. Contextual anomalies are not covered.
- Short series are hard: exact match is 0.59 on series of 50 to 100 points.
- 14% of the event-free series of the seen test set received at least one event.
- Shifts are located within a few points, not at the exact point.
- The seasonality step looks only for its candidate periods and can report a period that is not there.
- One variable at a time.

## Reference

M.S. thesis *Classification of Time Series Data Based on Statistical Properties Using Machine Learning Models*, Kerem Recep Gür, Middle East Technical University, Department of Computer Engineering.

Gür, K., Yazıcı, P., Erkaya, P., Türkmen, Y., Baytak, B., Güzel, İ., Karagöz, P., Yozgatlıgil, C. (2026). BeTiSe: A Comprehensive Benchmark Dataset for Univariate Time Series Stationarity and Structural Analysis. *Computer Sciences & Mathematics Forum*, 16(1), 24. https://doi.org/10.3390/cmsf2026016024
