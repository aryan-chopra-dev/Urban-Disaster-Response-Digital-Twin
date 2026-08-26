import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from src.forecasting.base import BaseForecaster
from src.utils.logger import logger

class ARIMAForecaster(BaseForecaster):
    """Statistical ARIMA/SARIMA model for aggregate demand forecasting."""

    def __init__(self, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0)):
        super().__init__(model_name=f"ARIMA_{order}_{seasonal_order}")
        self.order = order
        self.seasonal_order = seasonal_order
        self.fitted_model = None

    def fit(self, series: pd.Series, **kwargs) -> None:
        logger.info("Fitting ARIMA model with order=%s...", self.order)
        try:
            model = SARIMAX(series, order=self.order, seasonal_order=self.seasonal_order, enforce_stationarity=False)
            self.fitted_model = model.fit(disp=False)
            self.is_fitted = True
            logger.info("ARIMA model fitted successfully.")
        except Exception as e:
            logger.error("ARIMA fitting failed: %s. Using Naive fallback.", str(e))
            self.is_fitted = False

    def predict(self, horizon: int) -> pd.Series:
        if not self.is_fitted or self.fitted_model is None:
            logger.warning("ARIMA model is not fitted. Returning zeros.")
            return pd.Series([0.0] * horizon)
            
        forecast = self.fitted_model.forecast(steps=horizon)
        return pd.Series(forecast.values)
