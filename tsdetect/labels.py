"""Label sets of the detector. The order is the order of the network outputs."""

BASE_TYPES = ("stationary", "deterministic_trend", "stochastic_trend", "volatility")
EVENT_TYPES = ("collective_anomaly", "mean_shift", "point_anomaly", "trend_shift", "variance_shift")
SHIFT_TYPES = ("mean_shift", "trend_shift", "variance_shift")
CONTEXTUAL = "contextual_anomaly"            # found only by the optional CNN-BiLSTM model
EVENT_SOURCES = ("unet", "cnn_bilstm")       # where the five event types come from
