import pytest
from src.optimization.dispatch_optimizer import optimize_dispatch
from src.rl.disaster_env import DisasterEnv
from src.simulation.city_simulator import CitySimulator

def test_or_tools_optimization():
    incidents = [
        {"incident_id": "inc_1", "latitude": 40.7128, "longitude": -74.0060, "severity": "high"},
        {"incident_id": "inc_2", "latitude": 40.7306, "longitude": -73.9352, "severity": "medium"}
    ]
    resources = [
        {"resource_id": "res_1", "latitude": 40.7150, "longitude": -74.0020, "available": True},
        {"resource_id": "res_2", "latitude": 40.7280, "longitude": -73.9400, "available": True}
    ]

    res = optimize_dispatch(incidents, resources)
    assert res["status"] in ["OPTIMAL", "FEASIBLE"]
    assert "assignments" in res

def test_gymnasium_env():
    env = DisasterEnv()
    obs, info = env.reset(seed=42)
    assert obs.shape[0] > 0

    next_obs, reward, terminated, truncated, info = env.step(action=0)
    assert next_obs.shape[0] > 0
    assert isinstance(reward, float)

def test_city_simulator():
    config = {
        "name": "Test Flood",
        "rainfall_multiplier": 2.0,
        "incident_multiplier": 1.5,
        "hospital_capacity": 0.8
    }
    sim = CitySimulator(scenario_config=config, seed=42)
    summary = sim.run_simulation(duration_hours=6)

    assert summary["mean_response_time_min"] >= 0.0
    assert summary["total_resolved_incidents"] >= 0
