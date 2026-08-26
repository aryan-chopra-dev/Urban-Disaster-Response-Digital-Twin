import os
import joblib
import numpy as np
import pandas as pd
from typing import Any, Dict
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
import shap
import mlflow
from src.utils.logger import logger

class ClassificationExperiment:
    """Unified classification experiment framework supporting multiple models,
    evaluation metrics, MLflow logging, and SHAP explainability.
    """
    
    SUPPORTED_MODELS = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "decision_tree": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=42),
        "svm": SVC(probability=True, class_weight="balanced", random_state=42),
        "xgboost": XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    }

    def __init__(self, model_name: str = "random_forest", **kwargs):
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(f"Model '{model_name}' not supported. Pick from {list(self.SUPPORTED_MODELS.keys())}")
            
        self.model_name = model_name
        self.model = self.SUPPORTED_MODELS[model_name]
        if kwargs:
            self.model.set_params(**kwargs)
        self.is_trained = False
        self.feature_names = []
        self.thresholds = None

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Trains the classification model and records feature names."""
        logger.info("Training classification model: %s...", self.model_name)
        self.feature_names = list(X_train.columns)
        
        # Fit model
        from sklearn.pipeline import Pipeline
        if self.model_name == "xgboost":
            from sklearn.utils.class_weight import compute_sample_weight
            sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
            if isinstance(self.model, Pipeline):
                self.model.fit(X_train, y_train, clf__sample_weight=sample_weight)
            else:
                self.model.fit(X_train, y_train, sample_weight=sample_weight)
        else:
            self.model.fit(X_train, y_train)
            
        self.is_trained = True
        logger.info("Model %s trained successfully.", self.model_name)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Evaluates model performance returning a standard dictionary of metrics."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before calling evaluate().")
            
        logger.info("Evaluating model: %s...", self.model_name)
        y_pred = self.model.predict(X_test)
        
        # Predict probabilities if supported
        if hasattr(self.model, "predict_proba"):
            y_proba = self.model.predict_proba(X_test)
            try:
                roc_auc = float(roc_auc_score(y_test, y_proba, multi_class="ovr"))
            except Exception:
                roc_auc = 0.0
        else:
            roc_auc = 0.0

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        
        # Calculate per-class recall (specifically high-risk class 2)
        rec_per_class = recall_score(y_test, y_pred, average=None, zero_division=0)
        high_risk_recall = float(rec_per_class[2]) if len(rec_per_class) > 2 else float(rec_per_class[-1])
        
        cm = confusion_matrix(y_test, y_pred).tolist()

        # Calculate feature importances / coefficients
        importance_dict = {}
        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
            importance_dict = dict(zip(self.feature_names, [float(x) for x in importances]))
        elif hasattr(self.model, "coef_"):
            coefs = np.abs(self.model.coef_).mean(axis=0) if self.model.coef_.ndim > 1 else np.abs(self.model.coef_)
            importance_dict = dict(zip(self.feature_names, [float(x) for x in coefs]))

        metrics = {
            "model_name": self.model_name,
            "accuracy": acc,
            "precision_macro": prec,
            "recall_macro": rec,
            "f1_macro": f1,
            "high_risk_recall": high_risk_recall,
            "roc_auc": roc_auc,
            "confusion_matrix": cm,
            "feature_importance": importance_dict
        }

        # Log metrics to MLflow
        try:
            with mlflow.start_run(run_name=f"Classification_{self.model_name}", nested=True):
                mlflow.log_params(self.model.get_params())
                mlflow.log_metric("accuracy", acc)
                mlflow.log_metric("f1_macro", f1)
                mlflow.log_metric("high_risk_recall", high_risk_recall)
                mlflow.log_metric("roc_auc", roc_auc)
        except Exception as e:
            logger.debug("MLflow logging skipped: %s", str(e))

        logger.info("Evaluation complete for %s. F1: %.4f, High-Risk Recall: %.4f", self.model_name, f1, high_risk_recall)
        return metrics

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Returns class probabilities for inputs."""
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        else:
            preds = self.model.predict(X)
            # One-hot fallback
            n_classes = len(np.unique(preds))
            return np.eye(n_classes)[preds]

    def explain(self, X_sample: pd.DataFrame) -> Dict[str, float]:
        """Calculates SHAP feature importances for a given sample."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before explaining predictions.")
            
        logger.info("Generating SHAP explanations for %s...", self.model_name)
        try:
            if self.model_name in ["tree", "random_forest", "xgboost"]:
                explainer = shap.TreeExplainer(self.model)
                shap_values = explainer.shap_values(X_sample)
            else:
                explainer = shap.KernelExplainer(self.model.predict_proba, shap.sample(X_sample, min(50, len(X_sample))))
                shap_values = explainer.shap_values(X_sample)

            if isinstance(shap_values, list):
                # For multiclass, take mean absolute SHAP values across classes
                mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
            else:
                mean_abs_shap = np.abs(shap_values).mean(axis=0)

            return dict(zip(self.feature_names, [float(x) for x in mean_abs_shap]))
        except Exception as e:
            logger.warning("SHAP explanation failed: %s. Returning standard feature importance.", str(e))
            return getattr(self, "feature_importance", {})

    def save(self, file_path: str) -> None:
        """Saves trained model object to disk."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        joblib.dump({
            "model": self.model,
            "feature_names": self.feature_names,
            "model_name": self.model_name,
            "thresholds": self.thresholds
        }, file_path)
        logger.info("Saved model to %s", file_path)

    @classmethod
    def load(cls, file_path: str) -> "ClassificationExperiment":
        """Loads trained model object from disk."""
        data = joblib.load(file_path)
        exp = cls(model_name=data["model_name"])
        exp.model = data["model"]
        exp.feature_names = data["feature_names"]
        exp.thresholds = data.get("thresholds")
        exp.is_trained = True
        return exp
