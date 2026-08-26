import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from typing import Tuple
from src.forecasting.base import BaseForecaster
from src.utils.logger import logger


class MLForecaster(BaseForecaster):
    """Machine learning demand forecaster utilizing lag and calendar features."""

    def __init__(self, model_type: str = "xgboost"):
        super().__init__(model_name=f"MLForecaster_{model_type}")
        self.model_type = model_type
        if model_type == "xgboost":
            self.model = XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
        else:
            self.model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)

    def _create_lag_features(self, series: pd.Series, lags: list = [1, 2, 3, 6, 12, 24, 168]) -> Tuple[pd.DataFrame, pd.Series]:
        """Engineers lag features for supervised ML forecasting."""
        df = pd.DataFrame({"y": series})
        for lag in lags:
            df[f"lag_{lag}"] = df["y"].shift(lag)
            
        df = df.dropna()
        X = df.drop(columns=["y"])
        y = df["y"]
        return X, y

    def fit(self, series: pd.Series, **kwargs) -> None:
        logger.info("Fitting ML forecaster (%s) with lag features...", self.model_type)
        X, y = self._create_lag_features(series)
        if X.empty:
            logger.warning("Empty feature matrix for ML forecasting.")
            return
            
        self.model.fit(X, y)
        self.last_series = series
        self.is_fitted = True
        logger.info("ML forecaster fitted successfully.")

    def predict(self, horizon: int) -> pd.Series:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting.")
            
        # Recursive multi-step forecasting
        preds = []
        curr_series = self.last_series.copy()
        
        for _ in range(horizon):
            X, _ = self._create_lag_features(curr_series)
            if X.empty:
                preds.append(float(curr_series.iloc[-1]))
            else:
                next_pred = float(self.model.predict(X.iloc[[-1]])[0])
                preds.append(next_pred)
                
            # Append prediction to series for next step recursion
            new_idx = curr_series.index[-1] + 1 if isinstance(curr_series.index[-1], int) else curr_series.index[-1] + pd.Timedelta(hours=1)
            curr_series.loc[new_idx] = preds[-1]
            
        return pd.Series(preds)
