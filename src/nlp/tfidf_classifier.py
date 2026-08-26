import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from src.nlp.preprocessor import TextPreprocessor
from src.utils.logger import logger

class TFIDFClassifier:
    """Baseline TF-IDF classifier with Logistic Regression or SVM for incident text analysis."""

    def __init__(self, model_type: str = "logistic_regression", max_features: int = 1000):
        self.model_type = model_type
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(max_features=max_features, preprocessor=self.preprocessor.clean_text)
        
        if model_type == "svm":
            self.model = SVC(probability=True, random_state=42)
        else:
            self.model = LogisticRegression(max_iter=1000, random_state=42)
            
        self.is_fitted = False
        self.classes_ = []

    def fit(self, texts: List[str], labels: List[str]) -> None:
        logger.info("Fitting TF-IDF (%s) on %d text samples...", self.model_type, len(texts))
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)
        self.classes_ = list(self.model.classes_)
        self.is_fitted = True
        logger.info("TF-IDF model fitted successfully with %d features.", len(self.vectorizer.get_feature_names_out()))

    def predict(self, texts: List[str]) -> List[str]:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting.")
        X = self.vectorizer.transform(texts)
        return list(self.model.predict(X))

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting probabilities.")
        X = self.vectorizer.transform(texts)
        return self.model.predict_proba(X)

    def evaluate(self, texts: List[str], labels: List[str]) -> Dict[str, float]:
        preds = self.predict(texts)
        acc = float(accuracy_score(labels, preds))
        prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
        
        return {
            "model_type": f"TFIDF_{self.model_type}",
            "accuracy": acc,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1)
        }

    def save(self, file_path: str) -> None:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "model": self.model, "classes": self.classes_, "model_type": self.model_type}, file_path)
        logger.info("Saved TF-IDF model to %s", file_path)

    @classmethod
    def load(cls, file_path: str) -> "TFIDFClassifier":
        data = joblib.load(file_path)
        clf = cls(model_type=data["model_type"])
        clf.vectorizer = data["vectorizer"]
        clf.model = data["model"]
        clf.classes_ = data["classes"]
        clf.is_fitted = True
        return clf
