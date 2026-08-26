from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from typing import Dict, Any

class BaseForecaster(ABC):
    """Abstract base class for all time-series demand forecasting models."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.is_fitted = False

    @abstractmethod
    def fit(self, series: pd.Series, **kwargs) -> None:
        """Fits the time-series forecasting model."""
        pass

    @abstractmethod
    def predict(self, horizon: int) -> pd.Series:
        """Generates point forecasts for the specified horizon (e.g. 1h, 6h, 24h)."""
        pass

    def evaluate(self, y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
        """Calculates standard time-series forecast error metrics: MAE, RMSE, MAPE."""
        mae = float(np.mean(np.abs(y_true - y_pred)))
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        
        # Avoid division by zero in MAPE
        denom = np.where(y_true == 0, 1e-5, y_true)
        mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

        return {
            "model_name": self.model_name,
            "mae": mae,
            "rmse": rmse,
            "mape": mape
        }
