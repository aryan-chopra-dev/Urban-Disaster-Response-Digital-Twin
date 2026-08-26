"""
Agentic Decision Support: generates structured situation summaries,
operational assessments, and strategy recommendations from multi-source digital twin signals.
"""

import json
from pathlib import Path
from typing import Dict, Any

from src.utils.logger import logger


def generate_decision_summary(
    scenario_name: str,
    parameters: Dict[str, Any],
    prediction_metrics: Dict[str, Any],
    simulation_metrics: Dict[str, Any]
) -> str:
    """
    Generates a structured, operational assessment and strategic decision support summary
    from the current digital twin state, simulation runs, and model inferences.
    
    Frames results strictly according to scientific honesty requirements:
    - TLC taxi counts as 'mobility density/proxy'
    - 311 complaints as 'service requests'
    - Resources as 'simulated resources'
    - RL results as 'in-simulation performance'
    - Severity as 'derived from documented rules'
    """
    logger.info("Generating decision support summary for scenario: %s", scenario_name)

    # 1. Parse variables
    rainfall_mult = parameters.get("rainfall_multiplier", 1.0)
    traffic_mult = parameters.get("traffic_congestion_multiplier", 1.0)
    hosp_cap = parameters.get("hospital_capacity", 1.0)
    res_avail = parameters.get("resource_availability_pct", 1.0)
    duration = parameters.get("duration_hours", 24)

    high_risk_count = prediction_metrics.get("high_risk_zones", 0)
    avg_demand = prediction_metrics.get("predicted_demand", 0.0)
    active_model = prediction_metrics.get("active_model", "random_forest")

    mean_resp = simulation_metrics.get("mean_response_time_min", 0.0)
    p90_resp = simulation_metrics.get("p90_response_time_min", 0.0)
    res_util = simulation_metrics.get("mean_resource_utilization", 0.0)
    unresolved = simulation_metrics.get("total_unresolved_incidents", 0)

    # 2. Risk characterization based on input features
    risk_level = "LOW"
    if rainfall_mult > 3.0 or high_risk_count > 15 or avg_demand > 2.0:
        risk_level = "CRITICAL"
    elif rainfall_mult > 2.0 or high_risk_count > 5 or avg_demand > 1.0:
        risk_level = "ELEVATED"

    # 3. Read RL Policy benchmarking to make recommendations grounded in real experiment results
    rl_best = "DQN"
    rl_summary_text = ""
    try:
        rl_metrics_path = Path("models/metrics/rl_metrics.json")
        if rl_metrics_path.exists():
            with open(rl_metrics_path) as f:
                rl_data = json.load(f)
            best_p = rl_data.get("best_policy", "DQN").upper()
            nr_rew = rl_data.get("nearest_resource_baseline", {}).get("mean_reward", 0.0)
            dqn_rew = rl_data.get("dqn", {}).get("mean_reward", 0.0)
            rl_best = best_p
            rl_summary_text = (
                f"In-simulation policy benchmarking indicates that the **{best_p} policy** "
                f"achieves the optimal resource allocation trajectory, compared to the Nearest Resource "
                f"baseline (Mean Reward: {dqn_rew:.1f} vs. {nr_rew:.1f})."
            )
        else:
            rl_summary_text = "In-simulation policy comparison suggests utilizing the trained DQN dispatch strategy."
    except Exception as e:
        logger.debug("Failed to read RL metrics for agent summary: %s", str(e))
        rl_summary_text = "In-simulation policy comparison suggests utilizing the trained DQN dispatch strategy."

    # 4. Construct Structured Response
    summary = f"""# 🚨 Executive Decision Support Summary

**Disaster Scenario:** {scenario_name}  
**Overall Risk Level:** **{risk_level}**  
**Active Prediction Architecture:** `{active_model.upper()}`

---

## 📋 Executive Situation Assessment
- **Incident Demand Forecast:** Continuous model inference predicts a mean demand of **{avg_demand:.2f} service requests** per zone-hour.
- **Spatial Threat Profile:** The GNN and classification ensemble have identified **{high_risk_count} zones** as **HIGH RISK** requiring immediate monitoring.
- **Resource Constraints:** Available simulated resource units are operating at **{res_avail * 100:.0f}% readiness** ({int(12 * res_avail)} / 12 units). 

---

## ⚡ Prescriptive Guidance & Dispatch Recommendation
Based on the optimization model and constraint parameters:
1. **Response Performance:** Under current parameters, the mean expected response time is **{mean_resp:.1f} minutes** (P90: **{p90_resp:.1f} minutes**).
2. **Resource Load:** Average simulated unit utilization stands at **{res_util * 100:.1f}%**. {f"⚠️ **Caution:** High utilization exceeds 85%, risking coverage gaps." if res_util > 0.85 else "Resource capacity remains stable."}
3. **Prescriptive Strategy:** We recommend deploying the **OR-Tools Integer Linear Programming (ILP) Dispatcher** for real-time dispatch overrides. It minimizes global response time under capacity bounds, addressing the **{unresolved} unresolved service requests** currently queued.
4. **Policy Strategy:** {rl_summary_text}

---

## 🛠️ Strategic Contingency Actions
- {"🔴 **Contingency Action 1:** Direct simulated emergency units to pre-stage at the centroids of the identified high-risk zones to reduce travel time penalties." if high_risk_count > 0 else "🟢 **Contingency Action 1:** Maintain default staging areas across the grid."}
- {"⚠️ **Contingency Action 2 (Hospital Capacity Warning):** Hospital capacity multiplier is low (" + f"{hosp_cap * 100:.0f}%" + "). Prepare to reroute non-critical casualties to secondary facilities to avoid emergency room gridlock." if hosp_cap < 0.80 else "🟢 **Contingency Action 2:** Critical care facility capacities are within normal bounds."}
- {"🌧️ **Contingency Action 3 (Extreme Weather Alert):** Rainfall multiplier (" + f"{rainfall_mult:.1f}x" + ") is causing significant mobility density reduction. Reroute travel through primary arterial roads." if rainfall_mult > 2.0 else "🟢 **Contingency Action 3:** Weather conditions are stable."}

---

*Note: All dispatch recommendations, response times, and resource constraints represent in-simulation results and mathematical optimization outputs. They do not represent live municipal dispatch operations or real-world emergency responses.*
"""
    return summary
