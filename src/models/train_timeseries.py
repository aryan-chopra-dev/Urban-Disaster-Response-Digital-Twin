"""
Phase E: Time-Series Model Training — ARIMA & LSTM

Trains ARIMA and LSTM models on the real 265-hour aggregate incident
time-series from PostGIS zone_hour_features. Saves artifacts and metrics.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import timezone
from sqlalchemy import text

from src.data.db import engine
from src.utils.logger import logger
from src.forecasting.arima_model import ARIMAForecaster
from src.forecasting.lstm_model import LSTMForecaster

# ─── Config ────────────────────────────────────────────────────────────────
ARTIFACTS_DIR = Path("models/forecasting")
METRICS_DIR   = Path("models/metrics")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

TEST_HORIZON = 24          # forecast last 24 hours as test hold-out
ARIMA_ORDER  = (2, 1, 2)   # chosen based on ACF/PACF analysis
LSTM_SEQ_LEN = 24          # one day of hourly context
LSTM_EPOCHS  = 30
LSTM_HIDDEN  = 64

# ─── 1. Load Aggregate Hourly Time-Series ──────────────────────────────────
def load_aggregate_series() -> pd.Series:
    query = """
    SELECT date_trunc('hour', hour_timestamp) as ts,
           COALESCE(SUM(incident_count), 0) as total_incidents
    FROM zone_hour_features
    GROUP BY 1
    ORDER BY 1
    """
    df = pd.read_sql_query(text(query), con=engine)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.set_index("ts").sort_index()
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h", tz=timezone.utc), fill_value=0)
    df.index.name = "ts"
    logger.info("Loaded %d hourly aggregate rows. Range: %s -> %s", len(df), df.index.min(), df.index.max())
    return df["total_incidents"].astype(float)

series = load_aggregate_series()

# ─── 2. Train/Test Split ───────────────────────────────────────────────────
n_test = min(TEST_HORIZON, int(len(series) * 0.20))
n_train = len(series) - n_test

train_series = series.iloc[:n_train]
test_series  = series.iloc[n_train:]

logger.info("Train length: %d | Test length: %d", len(train_series), len(test_series))

# ─── 3. ARIMA Training ─────────────────────────────────────────────────────
logger.info("=== Fitting ARIMA%s ===", ARIMA_ORDER)
arima = ARIMAForecaster(order=ARIMA_ORDER)
arima.fit(train_series)

if arima.is_fitted:
    arima_preds = arima.predict(horizon=len(test_series))
    arima_preds.index = test_series.index[:len(arima_preds)]
    arima_metrics = arima.evaluate(test_series.iloc[:len(arima_preds)], arima_preds)
    
    # Save ARIMA artifact
    arima_path = ARTIFACTS_DIR / "arima.pkl"
    with open(arima_path, "wb") as f:
        pickle.dump(arima, f)
    
    logger.info("ARIMA Metrics: MAE=%.4f RMSE=%.4f MAPE=%.2f%%",
                arima_metrics["mae"], arima_metrics["rmse"], arima_metrics["mape"])
else:
    arima_metrics = {"mae": None, "rmse": None, "mape": None, "error": "ARIMA fitting failed"}
    logger.warning("ARIMA fitting failed.")

# ─── 4. LSTM Training ──────────────────────────────────────────────────────
logger.info("=== Fitting PyTorch LSTM (seq_len=%d, epochs=%d) ===", LSTM_SEQ_LEN, LSTM_EPOCHS)
lstm = LSTMForecaster(seq_length=LSTM_SEQ_LEN, hidden_size=LSTM_HIDDEN, epochs=LSTM_EPOCHS)

# LSTM requires at least seq_length + n_test samples to train
if len(train_series) > LSTM_SEQ_LEN + 1:
    lstm.fit(train_series)
    lstm_preds = lstm.predict(horizon=len(test_series))
    lstm_preds.index = test_series.index[:len(lstm_preds)]
    lstm_metrics = lstm.evaluate(test_series.iloc[:len(lstm_preds)], lstm_preds)
    
    # Save LSTM artifact via torch.save for model weights + pickle for wrapper state
    lstm_path = ARTIFACTS_DIR / "lstm.pkl"
    lstm_state = {
        "model_state_dict": lstm.model.state_dict(),
        "min_val": lstm.min_val,
        "max_val": lstm.max_val,
        "last_scaled_sequence": lstm.last_scaled_sequence,
        "seq_length": lstm.seq_length,
        "hidden_size": lstm.hidden_size,
        "num_layers": lstm.num_layers,
        "is_fitted": lstm.is_fitted
    }
    with open(lstm_path, "wb") as f:
        pickle.dump(lstm_state, f)
    
    logger.info("LSTM Metrics: MAE=%.4f RMSE=%.4f MAPE=%.2f%%",
                lstm_metrics["mae"], lstm_metrics["rmse"], lstm_metrics["mape"])
else:
    lstm_metrics = {"mae": None, "rmse": None, "mape": None, "error": "Insufficient training data for LSTM"}
    logger.warning("Insufficient training data for LSTM. Skipping.")

# ─── 5. Naive Baseline ─────────────────────────────────────────────────────
from src.forecasting.naive import NaiveForecaster
naive = NaiveForecaster()

naive.fit(train_series)
naive_preds = naive.predict(horizon=len(test_series))
naive_preds.index = test_series.index[:len(naive_preds)]
naive_metrics = naive.evaluate(test_series.iloc[:len(naive_preds)], naive_preds)
logger.info("Naive Baseline: MAE=%.4f RMSE=%.4f MAPE=%.2f%%",
            naive_metrics["mae"], naive_metrics["rmse"], naive_metrics["mape"])

# ─── 6. Save Metrics Summary ───────────────────────────────────────────────
metrics_summary = {
    "train_length": len(train_series),
    "test_horizon": len(test_series),
    "series_date_range": {
        "start": str(series.index.min()),
        "end": str(series.index.max())
    },
    "naive_baseline": naive_metrics,
    "arima": arima_metrics,
    "lstm": lstm_metrics
}

metrics_path = METRICS_DIR / "forecasting_metrics.json"
with open(metrics_path, "w") as f:
    json.dump(metrics_summary, f, indent=2)

print("\n=== PHASE E: TIME-SERIES TRAINING COMPLETE ===")
print(f"Training Series Length : {len(train_series)} hours")
print(f"Test Horizon           : {len(test_series)} hours")
print(f"\nNaive Baseline  MAE={naive_metrics['mae']:.3f}  RMSE={naive_metrics['rmse']:.3f}  MAPE={naive_metrics['mape']:.1f}%")
if arima_metrics.get("mae") is not None:
    print(f"ARIMA{ARIMA_ORDER}      MAE={arima_metrics['mae']:.3f}  RMSE={arima_metrics['rmse']:.3f}  MAPE={arima_metrics['mape']:.1f}%")
if lstm_metrics.get("mae") is not None:
    print(f"LSTM (PyTorch)  MAE={lstm_metrics['mae']:.3f}  RMSE={lstm_metrics['rmse']:.3f}  MAPE={lstm_metrics['mape']:.1f}%")
print(f"\nArtifacts: {ARTIFACTS_DIR}")
print(f"Metrics  : {metrics_path}")
