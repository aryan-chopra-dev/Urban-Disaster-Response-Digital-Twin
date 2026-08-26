import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import mlflow
from src.data.feature_store import get_train_val_test
from src.models.classification import ClassificationExperiment
from src.models.regression import RegressionExperiment
from src.utils.logger import logger

def run_classical_training_pipeline() -> None:
    logger.info("Initializing classical ML training pipeline...")
    
    # 1. Load real data from feature store
    train_df, val_df, test_df = get_train_val_test()
    if train_df.empty or val_df.empty or test_df.empty:
        logger.error("Feature store is empty or splits are invalid. Cannot train.")
        return
        
    # 2. Define features and target separation
    # Drop identifiers and potential target leakages
    drop_cols = ["hour_timestamp", "future_incident_count_1h", "future_incident_count_6h", "future_incident_count_24h", "future_high_risk"]
    feature_cols = [col for col in train_df.columns if col not in drop_cols]
    
    logger.info("Features used for modeling (%d): %s", len(feature_cols), feature_cols)
    
    # Classification splits
    X_train_c = train_df[feature_cols]
    y_train_c = train_df["future_high_risk"]
    X_val_c = val_df[feature_cols]
    y_val_c = val_df["future_high_risk"]
    X_test_c = test_df[feature_cols]
    y_test_c = test_df["future_high_risk"]
    
    # Regression splits
    X_train_r = train_df[feature_cols]
    y_train_r = train_df["future_incident_count_1h"]
    X_val_r = val_df[feature_cols]
    y_val_r = val_df["future_incident_count_1h"]
    X_test_r = test_df[feature_cols]
    y_test_r = test_df["future_incident_count_1h"]
    
    # 3. Create Preprocessing Pipeline
    # Standardize all columns, inputing missing values with mean
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler())
            ]), feature_cols)
        ]
    )
    
    # Save the standalone preprocessor artifacts
    os.makedirs("models/preprocessors", exist_ok=True)
    joblib.dump(preprocessor, "models/preprocessors/classification_preprocessor.joblib")
    joblib.dump(preprocessor, "models/preprocessors/regression_preprocessor.joblib")
    logger.info("Saved standalone classification and regression preprocessors.")

    # Set up MLflow tracking
    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment("Classical_ML_Training")
    
    classification_results = []
    regression_results = []
    
    # 4. Train Classifiers
    classifiers = ["logistic_regression", "knn", "decision_tree", "random_forest", "svm", "xgboost"]
    for clf_name in classifiers:
        logger.info("========================================")
        logger.info("Training Classifier: %s", clf_name)
        logger.info("========================================")
        
        # Instantiate experiment
        exp = ClassificationExperiment(model_name=clf_name)
        base_model = exp.model
        
        # Wrap in a scikit-learn Pipeline containing preprocessor
        pipeline_model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("clf", base_model)
        ])
        exp.model = pipeline_model
        
        try:
            # Subsample for SVM to prevent CPU freeze / out-of-memory
            if clf_name == "svm":
                logger.info("Subsampling training set for SVM to prevent OOM/timeouts...")
                sample_idx = X_train_c.sample(n=min(5000, len(X_train_c)), random_state=42).index
                X_tr = X_train_c.loc[sample_idx]
                y_tr = y_train_c.loc[sample_idx]
            else:
                X_tr = X_train_c
                y_tr = y_train_c
                
            exp.train(X_tr, y_tr)
            
            # Evaluate
            train_metrics = exp.evaluate(X_tr, y_tr)
            val_metrics = exp.evaluate(X_val_c, y_val_c)
            test_metrics = exp.evaluate(X_test_c, y_test_c)
            
            # Log additional test metrics to MLflow
            try:
                with mlflow.start_run(run_name=f"Test_Eval_Classification_{clf_name}", nested=True):
                    mlflow.log_metric("test_accuracy", test_metrics["accuracy"])
                    mlflow.log_metric("test_f1_macro", test_metrics["f1_macro"])
                    mlflow.log_metric("test_high_risk_recall", test_metrics["high_risk_recall"])
            except Exception as e:
                logger.debug("Additional MLflow test logging skipped: %s", str(e))
                
            # Save trained model pipeline artifact
            save_path = f"models/classification/{clf_name}.joblib"
            exp.save(save_path)
            
            classification_results.append({
                "model": clf_name,
                "train_acc": train_metrics["accuracy"],
                "train_f1": train_metrics["f1_macro"],
                "val_acc": val_metrics["accuracy"],
                "val_f1": val_metrics["f1_macro"],
                "test_acc": test_metrics["accuracy"],
                "test_f1": test_metrics["f1_macro"],
                "test_high_risk_recall": test_metrics["high_risk_recall"]
            })
        except Exception as ex:
            logger.error("Failed to train classifier %s: %s", clf_name, str(ex))
            
    # 5. Train Regressors
    regressors = ["linear_regression", "decision_tree", "random_forest", "xgboost"]
    for reg_name in regressors:
        logger.info("========================================")
        logger.info("Training Regressor: %s", reg_name)
        logger.info("========================================")
        
        # Instantiate experiment
        exp = RegressionExperiment(model_name=reg_name)
        base_model = exp.model
        
        # Wrap in a scikit-learn Pipeline containing preprocessor
        pipeline_model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("reg", base_model)
        ])
        exp.model = pipeline_model
        
        try:
            exp.train(X_train_r, y_train_r)
            
            # Evaluate
            train_metrics = exp.evaluate(X_train_r, y_train_r)
            val_metrics = exp.evaluate(X_val_r, y_val_r)
            test_metrics = exp.evaluate(X_test_r, y_test_r)
            
            # Log additional test metrics to MLflow
            try:
                with mlflow.start_run(run_name=f"Test_Eval_Regression_{reg_name}", nested=True):
                    mlflow.log_metric("test_mae", test_metrics["mae"])
                    mlflow.log_metric("test_rmse", test_metrics["rmse"])
                    mlflow.log_metric("test_r2", test_metrics["r2"])
            except Exception as e:
                logger.debug("Additional MLflow test logging skipped: %s", str(e))
                
            # Save trained model pipeline artifact
            save_path = f"models/regression/{reg_name}.joblib"
            exp.save(save_path)
            
            regression_results.append({
                "model": reg_name,
                "train_mae": train_metrics["mae"],
                "train_r2": train_metrics["r2"],
                "val_mae": val_metrics["mae"],
                "val_r2": val_metrics["r2"],
                "test_mae": test_metrics["mae"],
                "test_r2": test_metrics["r2"]
            })
        except Exception as ex:
            logger.error("Failed to train regressor %s: %s", reg_name, str(ex))

    # 6. Print Comparison Tables & Save JSON Metrics
    os.makedirs("models/metrics", exist_ok=True)
    
    df_clf = pd.DataFrame(classification_results)
    df_reg = pd.DataFrame(regression_results)
    
    df_clf.to_csv("models/metrics/classification_comparison.csv", index=False)
    df_reg.to_csv("models/metrics/regression_comparison.csv", index=False)
    
    with open("models/metrics/metrics_summary.json", "w") as f:
        json.dump({
            "classification": classification_results,
            "regression": regression_results
        }, f, indent=4)
        
    logger.info("Classification Comparison Table:\n%s", df_clf.to_string(index=False))
    logger.info("Regression Comparison Table:\n%s", df_reg.to_string(index=False))
    logger.info("Classical ML training pipeline completed successfully!")

if __name__ == "__main__":
    run_classical_training_pipeline()
