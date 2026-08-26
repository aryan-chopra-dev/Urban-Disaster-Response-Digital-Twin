import pytest
import requests

BASE_URL = "http://localhost:8000"

def test_health_endpoint():
    response = requests.get(f"{BASE_URL}/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data

def test_predict_risk_endpoint():
    payload = {
        "zone_id": 10,
        "features": {
            "precipitation_1h": 15.0,
            "incident_count": 3,
            "mobility_density": 2.0
        },
        "model_name": "random_forest"
    }
    response = requests.post(f"{BASE_URL}/predict/risk", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["zone_id"] == 10
    assert data["risk_category"] in ["LOW", "MEDIUM", "HIGH"]
    assert "probabilities" in data
    assert "confidence" in data
    assert "explanation" in data
    assert data["model_name"] == "random_forest"

def test_predict_demand_endpoint():
    payload = {
        "zone_id": 10,
        "features": {
            "precipitation_1h": 15.0,
            "incident_count": 3,
            "mobility_density": 2.0
        },
        "model_name": "xgboost"
    }
    response = requests.post(f"{BASE_URL}/predict/demand", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["zone_id"] == 10
    assert data["predicted_demand_1h"] >= 0.0
    assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert "confidence" in data
    assert "explanation" in data
    assert data["model_name"] == "xgboost"

def test_predict_missing_model_error():
    payload = {
        "zone_id": 1,
        "model_name": "non_existent_classifier_model"
    }
    response = requests.post(f"{BASE_URL}/predict/risk", json=payload)
    assert response.status_code == 404

def test_nlp_analysis_endpoint():
    payload = {
        "text": "Rising flood waters on 5th avenue near the bridge. Multiple vehicles stranded."
    }
    response = requests.post(f"{BASE_URL}/analyze/text", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["incident_type"] == "flood"
    assert data["severity"] in ["high", "medium", "low"]
    assert data["vehicle_involved"] is True

def test_dispatch_optimization_endpoint():
    payload = {
        "incidents": [
            {"incident_id": "inc_1", "latitude": 40.7128, "longitude": -74.0060, "severity": "high"}
        ],
        "resources": [
            {"resource_id": "res_1", "latitude": 40.7150, "longitude": -74.0020, "available": True}
        ]
    }
    response = requests.post(f"{BASE_URL}/simulate/optimize", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["OPTIMAL", "FEASIBLE"]
    assert "assignments" in data

def test_simulation_scenario_endpoint():
    payload = {
        "scenario_name": "flash_flood",
        "duration_hours": 6
    }
    response = requests.post(f"{BASE_URL}/simulate/scenario", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "mean_response_time_min" in data
    assert "total_resolved_incidents" in data

def test_agentic_summary_endpoint():
    payload = {
        "scenario_name": "Flash Flood",
        "parameters": {
            "rainfall_multiplier": 3.0,
            "traffic_congestion_multiplier": 1.5,
            "hospital_capacity": 0.8,
            "resource_availability_pct": 0.9,
            "duration_hours": 24
        },
        "prediction_metrics": {
            "high_risk_zones": 5,
            "predicted_demand": 1.2,
            "active_model": "random_forest"
        },
        "simulation_metrics": {
            "mean_response_time_min": 14.5,
            "p90_response_time_min": 25.0,
            "mean_resource_utilization": 0.75,
            "total_unresolved_incidents": 2
        }
    }
    response = requests.post(f"{BASE_URL}/agentic/summary", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "summary" in data
    assert "Executive Decision Support Summary" in data["summary"]

