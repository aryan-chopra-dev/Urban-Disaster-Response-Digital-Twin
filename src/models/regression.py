import os
import joblib
import numpy as np
import pandas as pd
from typing import Any, Dict
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import mlflow
from src.utils.logger import logger

class RegressionExperiment:
    """Unified regression experiment framework supporting linear baseline,
    tree models, XGBoost, residual evaluation, and MLflow tracking.
    """

    SUPPORTED_MODELS = {
        "linear_regression": LinearRegression(),
        "decision_tree": DecisionTreeRegressor(max_depth=10, random_state=42),
        "random_forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        "xgboost": XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    }

    def __init__(self, model_name: str = "linear_regression", **kwargs):
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(f"Model '{model_name}' not supported. Pick from {list(self.SUPPORTED_MODELS.keys())}")
            
        self.model_name = model_name
        self.model = self.SUPPORTED_MODELS[model_name]
        if kwargs:
            self.model.set_params(**kwargs)
        self.is_trained = False
        self.feature_names = []

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Trains the regression model."""
        logger.info("Training regression model: %s...", self.model_name)
        self.feature_names = list(X_train.columns)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        logger.info("Model %s trained successfully.", self.model_name)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Evaluates regression performance returning MAE, RMSE, R2, and residual stats."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before calling evaluate().")
            
        logger.info("Evaluating regression model: %s...", self.model_name)
        y_pred = self.model.predict(X_test)
        
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = float(r2_score(y_test, y_pred))
        
        residuals = y_test - y_pred
        res_mean = float(np.mean(residuals))
        res_std = float(np.std(residuals))

        metrics = {
            "model_name": self.model_name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "residual_mean": res_mean,
            "residual_std": res_std
        }

        # MLflow tracking
        try:
            with mlflow.start_run(run_name=f"Regression_{self.model_name}", nested=True):
                mlflow.log_params(self.model.get_params())
                mlflow.log_metric("mae", mae)
                mlflow.log_metric("rmse", rmse)
                mlflow.log_metric("r2", r2)
        except Exception as e:
            logger.debug("MLflow logging skipped: %s", str(e))

        logger.info("Evaluation complete for %s. MAE: %.4f, RMSE: %.4f, R2: %.4f", self.model_name, mae, rmse, r2)
        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generates continuous demand predictions."""
        return self.model.predict(X)

    def save(self, file_path: str) -> None:
        """Saves trained model artifact."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        joblib.dump({"model": self.model, "feature_names": self.feature_names, "model_name": self.model_name}, file_path)
        logger.info("Saved regression model to %s", file_path)

    @classmethod
    def load(cls, file_path: str) -> "RegressionExperiment":
        """Loads trained model artifact."""
        data = joblib.load(file_path)
        exp = cls(model_name=data["model_name"])
        exp.model = data["model"]
        exp.feature_names = data["feature_names"]
        exp.is_trained = True
        return exp
