import copy
from typing import Dict, Any
from src.simulation.city_simulator import CitySimulator
from src.utils.logger import logger

def run_counterfactual_analysis(base_scenario: Dict[str, Any], modifications: Dict[str, Any], duration_hours: int = 24) -> Dict[str, Any]:
    """Runs baseline scenario vs modified counterfactual scenario and compares outcomes.
    
    Example modifications:
    - rainfall +30% (rainfall_multiplier *= 1.3)
    - resources -20% (resource_availability_pct *= 0.8)
    - hospital capacity -25% (hospital_capacity *= 0.75)
    - incident volume +50% (incident_multiplier *= 1.5)
    """
    logger.info("Running counterfactual analysis with modifications: %s...", modifications)

    # 1. Baseline Run
    sim_base = CitySimulator(scenario_config=base_scenario, seed=42)
    base_res = sim_base.run_simulation(duration_hours=duration_hours)

    # 2. Counterfactual Run
    cf_scenario = copy.deepcopy(base_scenario)
    for k, v in modifications.items():
        if k == "rainfall_pct_change":
            cf_scenario["rainfall_multiplier"] = cf_scenario.get("rainfall_multiplier", 1.0) * (1.0 + v / 100.0)
        elif k == "resources_pct_change":
            cf_scenario["resource_availability_pct"] = cf_scenario.get("resource_availability_pct", 1.0) * (1.0 + v / 100.0)
        elif k == "hospital_capacity_pct_change":
            cf_scenario["hospital_capacity"] = cf_scenario.get("hospital_capacity", 1.0) * (1.0 + v / 100.0)
        elif k == "incident_volume_pct_change":
            cf_scenario["incident_multiplier"] = cf_scenario.get("incident_multiplier", 1.0) * (1.0 + v / 100.0)
        else:
            cf_scenario[k] = v

    sim_cf = CitySimulator(scenario_config=cf_scenario, seed=42)
    cf_res = sim_cf.run_simulation(duration_hours=duration_hours)

    # 3. Delta Comparison
    delta_resp = cf_res["mean_response_time_min"] - base_res["mean_response_time_min"]
    delta_unresolved = cf_res["unresolved_incidents_end"] - base_res["unresolved_incidents_end"]

    comparison = {
        "baseline_summary": base_res,
        "counterfactual_summary": cf_res,
        "modifications": modifications,
        "deltas": {
            "response_time_delta_min": round(delta_resp, 2),
            "unresolved_incidents_delta": delta_unresolved,
            "response_time_pct_change": round((delta_resp / max(1e-5, base_res["mean_response_time_min"])) * 100.0, 2)
        }
    }

    logger.info("Counterfactual complete. Response time delta: %+.2f min, Unresolved delta: %+d",
                delta_resp, delta_unresolved)
    return comparison
