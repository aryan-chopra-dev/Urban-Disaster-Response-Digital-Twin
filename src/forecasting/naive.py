import numpy as np
import pandas as pd
from src.forecasting.base import BaseForecaster
from src.utils.logger import logger

class NaiveForecaster(BaseForecaster):
    """Naive baseline forecaster: projects the last observed value forward."""

    def __init__(self):
        super().__init__(model_name="NaiveBaseline")
        self.last_value = 0.0

    def fit(self, series: pd.Series, **kwargs) -> None:
        self.last_value = float(series.iloc[-1]) if not series.empty else 0.0
        self.is_fitted = True

    def predict(self, horizon: int) -> pd.Series:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting.")
        return pd.Series([self.last_value] * horizon)

class MovingAverageForecaster(BaseForecaster):
    """Moving average forecaster: projects average of last N observations."""

    def __init__(self, window: int = 168): # 168 hours = 7 days
        super().__init__(model_name=f"MovingAverage_{window}h")
        self.window = window
        self.mean_value = 0.0

    def fit(self, series: pd.Series, **kwargs) -> None:
        if len(series) >= self.window:
            self.mean_value = float(series.iloc[-self.window:].mean())
        else:
            self.mean_value = float(series.mean()) if not series.empty else 0.0
        self.is_fitted = True

    def predict(self, horizon: int) -> pd.Series:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting.")
        return pd.Series([self.mean_value] * horizon)
