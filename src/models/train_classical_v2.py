import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
from src.data.feature_store import get_train_val_test
from src.models.classification import ClassificationExperiment
from src.utils.logger import logger

def tune_classification_thresholds(pipeline, X_val: pd.DataFrame, y_val: pd.Series):
    """Tunes hierarchical thresholds (t_high, t_med) on validation set to maximize macro F1."""
    if not hasattr(pipeline, "predict_proba"):
        return 0.33, 0.33
        
    y_proba = pipeline.predict_proba(X_val)
    best_f1 = -1.0
    best_t_high = 0.33
    best_t_med = 0.33
    
    # Extract probabilities once
    p_high = y_proba[:, 2] if y_proba.shape[1] > 2 else np.zeros(len(y_val))
    p_med = y_proba[:, 1] if y_proba.shape[1] > 1 else np.zeros(len(y_val))
    
    # Vectorized grid search
    for t_high in np.linspace(0.01, 0.80, 80):
        for t_med in np.linspace(0.01, 0.80, 80):
            y_pred = np.zeros(len(y_val))
            y_pred[p_med >= t_med] = 1
            y_pred[p_high >= t_high] = 2
            
            f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t_high = float(t_high)
                best_t_med = float(t_med)
                
    logger.info("Best validation thresholds: t_high=%.4f, t_med=%.4f (Macro F1: %.4f)",
                best_t_high, best_t_med, best_f1)
    return best_t_high, best_t_med

def apply_thresholds(y_proba: np.ndarray, t_high: float, t_med: float) -> np.ndarray:
    """Applies thresholds to class probabilities to generate predictions."""
    p_high = y_proba[:, 2] if y_proba.shape[1] > 2 else np.zeros(len(y_proba))
    p_med = y_proba[:, 1] if y_proba.shape[1] > 1 else np.zeros(len(y_proba))
    
    y_pred = np.zeros(len(y_proba))
    y_pred[p_med >= t_med] = 1
    y_pred[p_high >= t_high] = 2
    return y_pred

def run_v2_training_pipeline() -> None:
    logger.info("Initializing Remedated v2 ML training pipeline...")
    
    # 1. Load real data from feature store
    train_df, val_df, test_df = get_train_val_test()
    if train_df.empty or val_df.empty or test_df.empty:
        logger.error("Feature store is empty or splits are invalid. Cannot train.")
        return
        
    drop_cols = ["hour_timestamp", "future_incident_count_1h", "future_incident_count_6h", "future_incident_count_24h", "future_high_risk"]
    feature_cols = [col for col in train_df.columns if col not in drop_cols]
    
    # Classification splits
    X_train = train_df[feature_cols]
    y_train = train_df["future_high_risk"]
    X_val = val_df[feature_cols]
    y_val = val_df["future_high_risk"]
    X_test = test_df[feature_cols]
    y_test = test_df["future_high_risk"]
    
    # Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler())
            ]), feature_cols)
        ]
    )
    
    classification_results = []
    classifiers = ["logistic_regression", "knn", "decision_tree", "random_forest", "svm", "xgboost"]
    
    os.makedirs("models/classification/v2", exist_ok=True)
    
    for clf_name in classifiers:
        logger.info("========================================")
        logger.info("Training V2 Classifier: %s", clf_name)
        logger.info("========================================")
        
        exp = ClassificationExperiment(model_name=clf_name)
        base_model = exp.model
        
        pipeline_model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("clf", base_model)
        ])
        exp.model = pipeline_model
        
        # Subsample for SVM
        if clf_name == "svm":
            sample_idx = X_train.sample(n=min(5000, len(X_train)), random_state=42).index
            X_tr = X_train.loc[sample_idx]
            y_tr = y_train.loc[sample_idx]
        else:
            X_tr = X_train
            y_tr = y_train
            
        try:
            exp.train(X_tr, y_tr)
            
            # Tune thresholds on Validation set
            t_high, t_med = tune_classification_thresholds(exp.model, X_val, y_val)
            exp.thresholds = {"t_high": t_high, "t_med": t_med}
            
            # Evaluate on Test set using tuned thresholds
            y_proba_test = exp.predict_proba(X_test)
            y_pred_test = apply_thresholds(y_proba_test, t_high, t_med)
            
            acc = float(accuracy_score(y_test, y_pred_test))
            macro_f1 = float(f1_score(y_test, y_pred_test, average="macro", zero_division=0))
            weighted_f1 = float(f1_score(y_test, y_pred_test, average="weighted", zero_division=0))
            
            # Per-class metrics
            prec_per_class = precision_score(y_test, y_pred_test, average=None, zero_division=0)
            rec_per_class = recall_score(y_test, y_pred_test, average=None, zero_division=0)
            
            medium_precision = float(prec_per_class[1]) if len(prec_per_class) > 1 else 0.0
            medium_recall = float(rec_per_class[1]) if len(rec_per_class) > 1 else 0.0
            
            high_precision = float(prec_per_class[2]) if len(prec_per_class) > 2 else 0.0
            high_recall = float(rec_per_class[2]) if len(rec_per_class) > 2 else 0.0
            
            # AUC
            try:
                roc_auc = float(roc_auc_score(y_test, y_proba_test, multi_class="ovr"))
            except Exception:
                roc_auc = 0.0
                
            y_test_high = (y_test == 2).astype(int)
            p_high = y_proba_test[:, 2] if y_proba_test.shape[1] > 2 else np.zeros(len(y_test))
            try:
                pr_auc = float(average_precision_score(y_test_high, p_high))
            except Exception:
                pr_auc = 0.0
                
            # Save model to classification/v2
            save_path = f"models/classification/v2/{clf_name}.joblib"
            exp.save(save_path)
            
            # Count target classes
            unique, counts = np.unique(y_pred_test, return_counts=True)
            pred_dist = dict(zip([int(u) for u in unique], [int(c) for c in counts]))
            
            classification_results.append({
                "model": clf_name,
                "accuracy": acc,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "high_precision": high_precision,
                "high_recall": high_recall,
                "medium_precision": medium_precision,
                "medium_recall": medium_recall,
                "pr_auc": pr_auc,
                "roc_auc": roc_auc,
                "thresholds": {"t_high": t_high, "t_med": t_med},
                "test_predictions_distribution": pred_dist
            })
            logger.info("V2 Model %s evaluated successfully on test set.", clf_name)
        except Exception as ex:
            logger.error("Failed to train/evaluate v2 classifier %s: %s", clf_name, str(ex))
            import traceback
            traceback.print_exc()

    # Save v2 metrics JSON
    metrics_path = "models/metrics/classification_v2_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(classification_results, f, indent=4)
    logger.info("Saved v2 model metrics to %s", metrics_path)

if __name__ == "__main__":
    run_v2_training_pipeline()
