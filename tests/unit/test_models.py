import pytest
import pandas as pd
import numpy as np
from src.models.classification import ClassificationExperiment
from src.models.regression import RegressionExperiment
from src.models.clustering import ZoneClusteringPipeline

def test_classification_experiment():
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(100, 5), columns=[f"f_{i}" for i in range(5)])
    y = pd.Series(np.random.choice([0, 1, 2], 100))

    clf = ClassificationExperiment(model_name="random_forest")
    clf.train(X, y)
    metrics = clf.evaluate(X, y)

    assert metrics["accuracy"] >= 0.0
    assert "high_risk_recall" in metrics
    assert clf.is_trained is True

def test_regression_experiment():
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(100, 5), columns=[f"f_{i}" for i in range(5)])
    y = pd.Series(np.random.randn(100))

    reg = RegressionExperiment(model_name="linear_regression")
    reg.train(X, y)
    metrics = reg.evaluate(X, y)

    assert metrics["mae"] >= 0.0
    assert metrics["rmse"] >= 0.0
    assert reg.is_trained is True

def test_clustering_pipeline():
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(50, 6), columns=[f"f_{i}" for i in range(6)])

    pipe = ZoneClusteringPipeline()
    pca_res = pipe.fit_pca(X)
    assert pca_res["n_components_selected"] > 0

    km_res = pipe.fit_kmeans(X, k=3)
    assert km_res["n_clusters"] == 3
    assert "silhouette_score" in km_res

def test_model_inference():
    from src.models.inference import predict_risk, predict_demand
    
    sample_feat = {
        "zone_id": 1,
        "temperature": 12.5,
        "precipitation_1h": 15.0,
        "incident_count": 4,
        "mobility_density": 2.5
    }
    
    # Test risk prediction
    risk_res = predict_risk(sample_feat, model_name="random_forest")
    assert "risk_category" in risk_res
    assert risk_res["risk_category"] in ["LOW", "MEDIUM", "HIGH"]
    assert "probabilities" in risk_res
    assert "confidence" in risk_res
    assert risk_res["model_name"] == "random_forest"
    assert "explanation" in risk_res
    
    # Test demand prediction
    demand_res = predict_demand(sample_feat, model_name="xgboost")
    assert "predicted_demand_1h" in demand_res
    assert demand_res["predicted_demand_1h"] >= 0.0
    assert demand_res["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert "confidence" in demand_res
    assert demand_res["model_name"] == "xgboost"
    assert "explanation" in demand_res
    
    # Test error handling on missing model artifact
    with pytest.raises(FileNotFoundError):
        predict_risk(sample_feat, model_name="non_existent_model_xyz")

