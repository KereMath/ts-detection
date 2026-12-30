# ts-detection

A detector that describes a univariate time series: its **base type**, the **events** in it and **where** each event is, and from these whether the series is **stationary**.

| | |
|---|---|
| Base types | `stationary`, `deterministic_trend`, `stochastic_trend`, `volatility` |
| Event types | `point_anomaly`, `collective_anomaly`, `mean_shift`, `variance_shift`, `trend_shift`, and optionally `contextual_anomaly` |
| Also reported | seasonal periods, the location of every event, the stationarity decision |
| Input | one series of 50 to 10,000 points, any scale |

**Try it in the browser:** https://www.ts-detect.com

Classical unit-root and stationarity tests give one answer for the whole series. This system gives the reason and the place: a series can be a random walk with a mean shift at point 385, or a stationary base with three outliers.

## Two sets of models

The repository holds two sets of trained models. The first is the complete system. The second can take over its event part, or add contextual anomalies to it.

| | Segmentation network and gate (default) | CNN–BiLSTM event models (by Pınar Cemre Yazıcı) |
|---|---|---|
| Networks | one 8-level 1D U-Net for all event types and the base type, ensemble of 5; an InceptionTime stationarity gate, ensemble of 3 | six independent CNN–BiLSTM networks, one per event type |
| Gives | the base type, the five event types, the stationarity decision | the five event types and `contextual_anomaly`; no base type |
| An event is | a region of time steps, with a location | a time step, an interval or a change point |
| Reads | the series after the seasonality step | the series as given |
| Size | 15.6 M parameters per U-Net, 320 MB in all | 32,000 to 94,000 parameters per network, 1.9 MB in all |
| Use | `detector.predict(x)` | `detector.predict(x, events="cnn_bilstm")`; `detector.predict(x, contextual=True)` adds contextual anomalies to either |
| Results | the tables under Results | reported by their author in `tsdetect/betise_event_models/README.md` |

With `events="cnn_bilstm"` only the events change: the base type, the gate and the seasonal periods still come from the default system. The two sets of results come from different test sets and measures and cannot be compared.

## Pipeline

```
series
  │
  ▼
seasonality extraction      finds the seasonal periods and removes the seasonal component
  │
  ▼
standardize, pad            own mean and standard deviation; zero padding with a validity mask
  │
  ├──► segmentation network     8-level 1D U-Net, ensemble of 5
  │      per time step: probability of each of the 5 event types
  │      per series:    probability of each of the 4 base types
  │
  └──► stationarity gate        InceptionTime, ensemble of 3
         per series: probability of "stationary and event-free"
  │
  ▼
decision
  gate score ≥ threshold  →  stationary, no events
  otherwise               →  base type with the highest probability;
                             an event wherever its probability reaches the threshold of its type

with events="cnn_bilstm" the events come instead from the CNN–BiLSTM event models,
which read the series as given; contextual=True adds the contextual anomalies they find
```

The series is stationary when the base type is `stationary`, no event is found and no seasonal period is found.

## Install

```bash
pip install tsdetect
```

The package is on [PyPI](https://pypi.org/project/tsdetect/). The weights (about 320 MB) are downloaded from the [Hugging Face Hub](https://huggingface.co/keremath/ts-detection) on first use and cached. To work with the code, the scripts and the tests, clone the repository instead; it holds the same weights in `weights/`:

```bash
git clone https://github.com/KereMath/ts-detection.git
cd ts-detection
pip install -e .
```

Python 3.10 or newer. A GPU is not needed for inference. The CNN–BiLSTM event models need torch 2.5 or newer (`pip install "tsdetect[event-models]"`).

## Use

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KereMath/ts-detection/blob/main/notebooks/quickstart.ipynb) A notebook that runs in the browser: one series, several series, your own CSV file.

```python
import numpy as np
from tsdetect import Detector

detector = Detector()                     # loads the weights once: weights/ of a clone, otherwise from the Hub
x = np.loadtxt("series.csv")              # one value per line

result = detector.predict(x)
result.stationary        # False
result.base              # 'stochastic_trend'
result.seasonal_periods  # [24]
result.events            # [Event(type='collective_anomaly', start=60, end=85, location=60, score=0.9999)]
```

`start` and `end` bound the region (end excluded). `location` is the time step of the highest probability for a point anomaly, the midpoint of the region for a shift, and the start for a collective anomaly. `result.event_probabilities` holds the probabilities at every time step, `result.to_dict()` a JSON-ready summary.

Options of `predict`:

| Option | Default | Meaning |
|---|---|---|
| `deseasonalize` | `True` | run the seasonality step first |
| `candidate_periods` | `7, 12, 24, 52` | periods the seasonality step may choose from |
| `gate_threshold` | `"default"` (0.95) | `"balanced"` (0.48), a number, or `None` to switch the gate off |
| `events` | `"unet"` | `"cnn_bilstm"`: take the five event types from the CNN–BiLSTM models instead of the segmentation network |
| `contextual` | `False` | also look for contextual anomalies |

`series` is any one-dimensional array of at least 16 values without missing values; the scale does not matter. One series per call.

**Which gate threshold.** Both were chosen on validation data and both are in `weights/config.json`. Use the default when you want the description of the series, and `"balanced"` when only the stationarity answer matters:

| `gate_threshold` | Exact match, seen combinations | Stationarity F1, balanced set |
|---|---|---|
| `"default"` (0.95) | 0.790 | 0.921 |
| `"balanced"` (0.48) | 0.781 | 0.971 |
| `None` (no gate) | 0.790 | 0.876 |

### The gate alone

For the stationarity question the gate can be used without the segmentation network. It loads about 5 MB instead of 320 MB and reaches F1 0.970 on the balanced set:

```python
from tsdetect import StationarityClassifier

gate = StationarityClassifier()
answer = gate.predict(x)                  # threshold="balanced"; "default" or a number also work
answer.stationary        # True when the score reaches the threshold and no seasonal period is found
answer.score             # probability that the series is stationary and event-free
```

### The CNN–BiLSTM event models

The six models are in `tsdetect/betise_event_models/`, with the code and weights of their author unchanged.

```python
result = detector.predict(x, events="cnn_bilstm")   # the five event types from the CNN–BiLSTM models
result = detector.predict(x, contextual=True)       # the default system, plus contextual anomalies
result.event_source      # 'unet' or 'cnn_bilstm'
```

- With `events="cnn_bilstm"` a gate score at or above the threshold still means "stationary, no events".
- `contextual=True` works with either source. A contextual anomaly is an event of type `contextual_anomaly` and, like any event, makes the series non-stationary; the gate does not cover it. This model runs its own seasonal analysis and takes a few seconds per series.
- The CNN–BiLSTM models receive the series as given, before the seasonality step, and apply their own preprocessing, as their author specifies.
- Their events have another shape. A point anomaly is one event per flagged time step. A shift is one change point: `start` is the first time step of the new regime and `end` is `start + 1`. An anomaly interval has `location` at its start. `score` is the score of the model there; for a shift it is a boundary score. Two shifts of one type are at least 10% of the series apart. `result.event_probabilities` then holds the scores of these models, and `result.contextual_probabilities` those of the contextual model.
- The six models decide independently of each other, so the same time steps can be reported by more than one of them.

The models can also be used on their own: `from tsdetect.betise_event_models import EventModels`.

### Command line

In a clone of the repository:

```bash
python scripts/predict.py series.csv                       # one value per line, or one comma-separated line
python scripts/predict.py table.csv --column value         # a table with a header
python scripts/predict.py series.csv --gate balanced
python scripts/predict.py series.csv --stationarity-only   # the gate alone
python scripts/predict.py series.csv --events cnn_bilstm   # the five event types from the CNN–BiLSTM models
python scripts/predict.py series.csv --contextual          # also look for contextual anomalies
python examples/quickstart.py                              # ten example series with their true labels
```

### Demo page

`python demo/app.py` starts the demo page on your own machine: choose an example, paste a series or upload a file (CSV, TXT, XLSX, XLS, Parquet, NPZ), and read the result from a chart. It needs `fastapi` and `uvicorn`; see `demo/README.md`.

## Method

**Seasonality extraction.** The seasonality detection and extraction pipeline of BeTiSe, written by Pınar Cemre Yazıcı (`tsdetect/seasonality.py`, MIT license). It looks for the candidate periods with periodogram, decomposition and Fourier evidence, also tests for seasonal ARMA structure, and removes what it finds. The networks never see seasonality in training; this step is what makes seasonal series usable. The code is hers, with one change made in version 1.1.2: a fitted seasonal ARMA model keeps only the numbers this step reads from it. The results are the same, and a series of 10,000 points with a strong cycle needs 0.2 GB of memory in place of 8 GB.

**Segmentation network.** A one-dimensional U-Net with 8 pooling levels (15.6 M parameters, receptive field 9,204 points). Its decoder gives five probabilities at every time step, one per event type; its bottleneck, pooled over the observed part of the series, gives the base type. Series are padded to one of 15 lengths between 256 and 10,240, and batch normalization keeps separate running statistics for each padded length. Five networks trained with different seeds are averaged.

**Stationarity gate.** A separate InceptionTime classifier trained for a single question, on equal numbers of event-free stationary series and other series. It exists because the segmentation network alone misses many event-free stationary series (recall 0.788 on the balanced set below): one false event anywhere in the series is enough.

**Thresholds.** One threshold per event type, chosen on the validation set by coordinate ascent on exact match. They are stored in `weights/config.json`.

**CNN–BiLSTM event models** (the second source of events, by P. C. Yazıcı). Six small networks, one per event type, each trained on its own. A network is a one-dimensional convolution (kernel 7, 64 channels) followed by a bidirectional LSTM (64 units in each direction); a small head reads both and gives one score at every time step. The networks have 80,000 to 94,000 parameters, the contextual one 32,000. The two anomaly networks mark the time steps whose score reaches 0.5. The three shift networks have a second head that scores every time step as the boundary between two regimes; the change points are the peaks of this score that reach a threshold chosen on validation data (0.98 for mean, 0.90 for variance and 0.80 for trend shifts), at least 10% of the series apart and not in its last 10%. The mean-shift network also receives, for every time step, the difference between the mean of the window after it and the mean of the window before it, at widths 8, 32 and 128. The contextual-anomaly network (a smaller convolution and LSTM) receives the series and a version with the seasonal component removed, puts every time step into one of three classes and keeps the runs of at least 10 time steps of the contextual class. The training of these networks is not part of this repository.

## Results

Synthetic benchmark generated with [BeTiSe](https://doi.org/10.3390/cmsf2026016024), series of 50 to 10,000 points. Training used 45 combinations of a base type with at most two event types. *Unseen* combinations carry three to five event types and were never trained on. Exact match means the base type and the whole set of event types are correct. Figures are for the segmentation ensemble; the gate at 0.95 leaves them unchanged.

| Test set | Series | Exact match | Base accuracy | Event-set accuracy |
|---|---|---|---|---|
| Seen combinations | 22,500 | 0.790 | 0.941 | 0.828 |
| Unseen combinations | 5,394 | 0.730 | 0.969 | 0.742 |
| Seen combinations, fresh | 22,500 | 0.789 | | |
| Unseen combinations, fresh | 5,397 | 0.742 | | |

The fresh sets were used once, at the end, and entered no choice. The network was chosen with the first unseen set after its results were seen; every other choice and every threshold comes from the validation set.

**Location.** Point anomalies are found at the exact time step (event-level F1 0.906 on seen and 0.935 on unseen combinations, with zero tolerance). Break points of shifts are found within 5 points with an F1 of 0.900 on seen and 0.869 on unseen combinations.

**Stationarity decision** on 22,000 event-free stationary series and 22,000 other series:

| Method | Precision | Recall | F1 |
|---|---|---|---|
| ADF | 0.736 | 0.927 | 0.821 |
| KPSS | 0.797 | 0.860 | 0.827 |
| ADF or KPSS | 0.725 | 0.970 | 0.830 |
| This system, gate at 0.95 | 0.984 | 0.865 | 0.921 |
| This system, gate at 0.48 | 0.963 | 0.979 | 0.971 |
| Gate alone, at 0.48 | 0.964 | 0.977 | 0.970 |

**Seasonal series.** 4,400 synthetic series with a seasonal component added to a base type and at most one event; the networks were not retrained. Exact match of base type and event:

| Series | Count | Without the seasonality step | With it |
|---|---|---|---|
| One seasonal period | 1,200 | 0.49 | 0.81 |
| Two seasonal periods | 800 | 0.49 | 0.84 |
| No seasonality (control) | 1,200 | 0.79 | 0.79 |

**Real series.** On 13 labelled real series from the literature the network found the base type of all 13 and the full label of 8. Most errors were false events: 4 of the 10 event-free series received one. The series are not redistributed here.

## Reproducing the results

Every number above except the real series is computed by one script from the test data package (`ts-detection-test-data.zip`, 1.9 GB, in the [Zenodo record](https://doi.org/10.5281/zenodo.25627752) of the data; not part of this repository):

```bash
python scripts/reproduce.py --data <test package>                           # every table
python scripts/reproduce.py --data <test package> --table main location     # some of them
```

| `--table` | Prints | Folders of the package |
|---|---|---|
| `main` | the first table with and without the gate, exact match by length, false events | `seen/`, `unseen/`, `seen_fresh/`, `unseen_fresh/` |
| `location` | point anomalies and break points of shifts | the same four |
| `stationarity` | the stationarity table, with the ADF and KPSS rows | `stationarity/` |
| `seasonal` | the seasonal table, the periods found and the false periods | `seasonal/` |

With a GPU the networks take a few minutes; on a CPU the whole run takes a few hours. The ADF and KPSS tests and the seasonality step always run on the CPU, in `--workers` processes; `--cache <directory>` keeps their outputs for a later run, and `--out <file>` writes every number as JSON. The package has its own README with the format of the files, which is that of the training data.

A rerun is not bit-identical to the recorded run. On another device or with other library versions, one or two series of a test set change their decision, the edge of a detected region can move by a point, and a few seasonal ARMA fits end differently. On our rerun every number of the tables above came out within 0.002 of the recorded one, and most are identical. The closest call is the exact match on unseen combinations: 3,940 of 5,394 series in the recorded run (0.7304, given as 0.730), 3,941 in the rerun (0.731).

## Training

The released weights were trained with the procedure below. The scripts are a cleaned version of the code that produced them: on the validation set they reproduce the recorded decisions for all 2,700 series, and the threshold rules reproduce the released thresholds. A full training run has not been repeated with this version.

```bash
python scripts/train_unet.py --data <package>/unet --out <weights>     # 5 networks, then event thresholds
python scripts/train_gate.py --data <package>/gate --out <weights>     # 3 gates, then gate thresholds
python scripts/evaluate.py   --data <package>/unet --weights <weights> --split validation
```

- **Segmentation network:** Adam, learning rate 1e-3, mixed precision, batches of 64 series from one padded length (fewer for long series, at most 320,000 points). Loss: cross-entropy for the base type plus weighted binary cross-entropy for the event types over the observed time steps. Targets: an anomaly marks its own time steps; a shift marks a band of `max(2, 2% of the length)` points on each side of its break point. Before every validation pass the batch-normalization statistics of each padded length are estimated again. Early stopping with patience 10; seeds 0 to 4.
- **Gate:** 176,000 series, half event-free stationary, half taken equally from the other 44 groups, with the same length distribution on both sides. Binary cross-entropy, early stopping with patience 6 on a class-balanced validation loss; seeds 0 to 2.

**Training data.** Synthetic series generated with [BeTiSe](https://github.com/ismailguzel/betise). The data package (`ts-detection-training-data.zip`, 11.6 GB, in the same [Zenodo record](https://doi.org/10.5281/zenodo.25627752)) is not part of this repository. It has one folder per network, each holding everything that network was trained on, and its own README:

| Folder | File | Content |
|---|---|---|
| `unet/` | `series.npz` | 449,999 series in 45 groups (10,000 per group): `values`, all series end to end as generated, and `lengths` |
| | `records.json` | one record per series; `group` is its group number |
| | `events.json` | per series, its events as `[type, start, end]` |
| | `groups.json` | group number → base type (`base`) and event types (`events`) |
| | `validation_idx.npy` | indices of the 2,700 validation series (60 per group) |
| `gate/` | `train.npz` | 176,000 series as generated, with `label` (1: stationary and event-free), `group`, `cell` and `unet_index` |
| | `validation.npz` | the 2,700 validation series, in the same format |
| | `threshold_set.npz` | 3,000 event-free stationary series used only to choose the gate thresholds, in the same format |
| | `groups.json` | copy of the file in `unet/` |

The folders overlap so that neither needs the other: 97,940 of the gate's training series and its validation series are also in `unet/` (`unet_index` gives their place there). The other 78,060 training series of the gate are event-free stationary series generated for the gate alone.

## Repository

```
tsdetect/            the package
  detector.py          pipeline and decision
  seasonality.py       seasonality extraction (BeTiSe, P. C. Yazıcı)
  cnn_bilstm.py        the CNN–BiLSTM event models as a second source of events
  betise_event_models/ those models: code, weights and README (P. C. Yazıcı), unchanged
  unet.py  gate.py     the two networks
  preprocess.py        standardization, padding levels
  training/            data reader, training loops, threshold selection
weights/             5 + 3 networks (safetensors), config.json, model card
scripts/             predict, reproduce, train_unet, train_gate, evaluate, push_to_hub
examples/            ten example series and a quick-start script
notebooks/           the same quick start as a notebook, for Colab
demo/                a web page for the detector
tests/               the released weights and the CNN–BiLSTM models against reference outputs, the location measures, the demo page
```

The weights are also on the Hugging Face Hub as [`keremath/ts-detection`](https://huggingface.co/keremath/ts-detection). Outside a clone, `Detector()` downloads them from there and `StationarityClassifier()` downloads only the gate; `from_pretrained("<user>/<name>")` takes another model repository. `weights/` is laid out as that model repository; `python scripts/push_to_hub.py <user>/<name>` uploads it, with the CNN–BiLSTM models, to a repository of your own.

```bash
pip install -e ".[test]" && pytest
```

## Limitations

- Trained on synthetic data from one generator, on series of 50 to 10,000 points. Series longer than 10,000 points run but were not tested.
- The segmentation network detects the five event types above. Contextual anomalies are found only with `contextual=True`, by a separate model; the test sets here hold no contextual anomalies, so that model has no row in the tables.
- Short series are hard: exact match is 0.59 on series of 50 to 100 points and 0.81 to 0.90 on longer ones (seen combinations).
- Events are sometimes reported where there are none: 14% of the event-free series of the seen test set received at least one event.
- Shifts are located within a few points, not at the exact point.
- In the data, events of different types are at least 10 points apart; overlapping events were not measured.
- The seasonality step looks only for the candidate periods it is given, can report a period that is not there (76 of the 1,200 control series) and takes about 10 seconds on a series of 10,000 points.
- One variable at a time.

## Credits

This repository accompanies the M.S. thesis *Classification of Time Series Data Based on Statistical Properties Using Machine Learning Models* by Kerem Recep Gür (Middle East Technical University, Department of Computer Engineering).

The seasonality extraction is by Pınar Cemre Yazıcı and is part of the BeTiSe project; its license is in `third_party/betise/LICENSE`. The CNN–BiLSTM event models in `tsdetect/betise_event_models/` are also hers and are distributed here unchanged, with her README. The training data comes from the BeTiSe generator:

> Gür, K., Yazıcı, P., Erkaya, P., Türkmen, Y., Baytak, B., Güzel, İ., Karagöz, P., Yozgatlıgil, C. (2026). BeTiSe: A Comprehensive Benchmark Dataset for Univariate Time Series Stationarity and Structural Analysis. *Computer Sciences & Mathematics Forum*, 16(1), 24. https://doi.org/10.3390/cmsf2026016024

The training data, the test data, the weights and the six CNN–BiLSTM event models (`ts-detection-event-models.zip`) are archived on Zenodo:

> Gür, K., Yazıcı, P. C., Erkaya, P., Türkmen, Y., Baytak, B., Güzel, İ., Karagöz, P., Yozgatlıgil, C. (2026). ts-detection Dataset: Synthetic Time Series with Base Type, Event Type and Event Location Labels. Zenodo. https://doi.org/10.5281/zenodo.25627752
