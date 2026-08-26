import numpy as np
import pandas as pd
from typing import Dict, Any, List
from src.utils.logger import logger

class CitySimulator:
    """Urban Disaster Digital Twin Simulation Engine.
    
    Simulates real-time dynamics of city infrastructure, emergency resource dispatch,
    road closures, weather escalation, and incident resolution under competing policies.
    """

    def __init__(self, scenario_config: Dict[str, Any], seed: int = 42, num_zones: int = 16, num_resources: int = 12):
        self.scenario_config = scenario_config
        self.seed = seed
        self.num_zones = num_zones
        self.num_resources = num_resources
        np.random.seed(seed)

        # Initialize Digital Twin State state_t
        self.current_hour = 0
        self.incidents = []
        self.zone_risks = np.random.uniform(0.1, 0.4, num_zones)
        self.road_status = {f"road_{i}": "open" for i in range(num_zones)}
        self.traffic_congestion = np.ones(num_zones) * scenario_config.get("traffic_congestion_multiplier", 1.0)
        self.hospital_capacity = scenario_config.get("hospital_capacity", 0.8)
        
        # Resources initialization
        self.resources = [
            {
                "resource_id": f"res_{i}",
                "resource_type": "ambulance" if i < 4 else ("fire_unit" if i < 8 else "rescue_unit"),
                "zone_id": i % num_zones,
                "status": "available",
                "latitude": 40.7128 + np.random.uniform(-0.1, 0.1),
                "longitude": -74.0060 + np.random.uniform(-0.1, 0.1)
            }
            for i in range(num_resources)
        ]

    def get_state(self) -> Dict[str, Any]:
        """Exposes current Digital Twin state vector."""
        return {
            "current_hour": self.current_hour,
            "active_incidents_count": len([inc for inc in self.incidents if inc["status"] == "active"]),
            "zone_risks": self.zone_risks.tolist(),
            "traffic_congestion": self.traffic_congestion.tolist(),
            "hospital_capacity": self.hospital_capacity,
            "resources_available": len([r for r in self.resources if r["status"] == "available"]),
            "resources": self.resources
        }

    def step(self, policy_action=None) -> Dict[str, Any]:
        """Advances simulation by 1 hour timestep."""
        self.current_hour += 1

        # 1. Incident Generation & Escalation
        mult = self.scenario_config.get("incident_multiplier", 1.5)
        new_incidents_count = int(np.random.poisson(lam=0.8 * mult))
        
        for _ in range(new_incidents_count):
            zid = int(np.random.choice(self.num_zones, p=self.zone_risks / np.sum(self.zone_risks)))
            self.incidents.append({
                "incident_id": f"inc_{self.current_hour}_{len(self.incidents)}",
                "zone_id": zid,
                "severity": np.random.choice(["low", "medium", "high"], p=[0.5, 0.3, 0.2]),
                "status": "active",
                "created_hour": self.current_hour,
                "latitude": 40.7128 + np.random.uniform(-0.05, 0.05),
                "longitude": -74.0060 + np.random.uniform(-0.05, 0.05)
            })

        # 2. Execute Policy Action / Dispatch
        resolved_count = 0
        response_times = []
        
        active = [inc for inc in self.incidents if inc["status"] == "active"]
        available_res = [r for r in self.resources if r["status"] == "available"]

        # Simple greedy or policy-driven resolution
        for inc in active:
            if not available_res:
                break
            res = available_res.pop(0)
            res["status"] = "dispatched"
            inc["status"] = "resolved"
            resolved_count += 1
            res_time = abs(res["zone_id"] - inc["zone_id"]) * 4.0 * self.traffic_congestion[inc["zone_id"]]
            response_times.append(res_time)
            res["status"] = "available"

        # 3. Update Metrics
        unresolved = len([inc for inc in self.incidents if inc["status"] == "active"])
        mean_resp = float(np.mean(response_times)) if response_times else 0.0

        return {
            "hour": self.current_hour,
            "resolved_incidents": resolved_count,
            "unresolved_incidents": unresolved,
            "mean_response_time": mean_resp,
            "resource_utilization": float((self.num_resources - len(available_res)) / self.num_resources)
        }

    def run_simulation(self, duration_hours: int = 24, policy=None) -> Dict[str, Any]:
        """Runs multi-hour digital twin simulation and returns summary performance metrics."""
        logger.info("Running Digital Twin simulation for %d hours under scenario '%s'...",
                    duration_hours, self.scenario_config.get("name", "Custom"))
        
        hourly_logs = []
        for _ in range(duration_hours):
            log = self.step(policy_action=policy)
            hourly_logs.append(log)

        df_logs = pd.DataFrame(hourly_logs)
        
        resp_times = df_logs["mean_response_time"].values
        mean_resp = float(np.mean(resp_times))
        p90_resp = float(np.percentile(resp_times, 90)) if len(resp_times) > 0 else 0.0

        summary = {
            "scenario_name": self.scenario_config.get("name", "Custom"),
            "duration_hours": duration_hours,
            "mean_response_time_min": mean_resp,
            "p90_response_time_min": p90_resp,
            "total_resolved_incidents": int(df_logs["resolved_incidents"].sum()),
            "unresolved_incidents_end": int(df_logs["unresolved_incidents"].iloc[-1]),
            "mean_resource_utilization": float(df_logs["resource_utilization"].mean())
        }
        
        logger.info("Simulation complete. Mean Response Time: %.2f min, Unresolved End: %d",
                    mean_resp, summary["unresolved_incidents_end"])
        return summary
