import time
import numpy as np
from typing import List, Dict, Any
from ortools.linear_solver import pywraplp
from src.utils.logger import logger

class DispatchOptimizer:
    """Constrained Integer Linear Programming (ILP) optimizer for emergency dispatch using Google OR-Tools."""

    def __init__(self):
        # Create the SCIP integer programming solver backend
        self.solver = pywraplp.Solver.CreateSolver("SCIP")
        if not self.solver:
            # Fallback to CBC
            self.solver = pywraplp.Solver.CreateSolver("CBC")

    def optimize_dispatch(self, incidents: List[Dict[str, Any]], resources: List[Dict[str, Any]], road_graph=None) -> Dict[str, Any]:
        """Solves optimal global resource-to-incident assignment under constraints."""
        start_time = time.time()
        logger.info("Solving global dispatch optimization for %d incidents and %d resources using OR-Tools...",
                    len(incidents), len(resources))

        if not incidents or not resources:
            return {"assignments": {}, "objective_value": 0.0, "solve_time_sec": 0.0, "status": "OPTIMAL"}

        num_incidents = len(incidents)
        num_resources = len(resources)

        # Clear solver
        self.solver.Clear()

        # Decision variables: x[i, j] = 1 if resource i is assigned to incident j
        x = {}
        for i in range(num_resources):
            for j in range(num_incidents):
                x[i, j] = self.solver.BoolVar(f"x_{i}_{j}")

        # Cost Matrix Computation
        # Cost = Travel Time + Penalty for Capability Mismatch + Unresolved Penalty
        cost = np.zeros((num_resources, num_incidents))
        
        for i, res in enumerate(resources):
            for j, inc in enumerate(incidents):
                # Calculate travel distance & time
                rlat, rlon = res.get("latitude", 40.7128), res.get("longitude", -74.0060)
                ilat, ilon = inc.get("latitude", 40.7128), inc.get("longitude", -74.0060)
                dist_km = np.sqrt((rlat - ilat)**2 + (rlon - ilon)**2) * 111.0
                travel_time_min = dist_km * 2.0 # ~30km/h average

                # Capability check penalty
                req_types = inc.get("resource_requirements", ["general_dispatch"])
                res_type = res.get("resource_type", "ambulance")
                
                capability_map = {
                    "rescue": ["rescue_unit", "fire_unit"],
                    "fire": ["fire_unit"],
                    "medical": ["ambulance"],
                    "maintenance": ["maintenance_unit"],
                    "police": ["police_unit"]
                }
                
                is_match = any(res_type in capability_map.get(req, [res_type]) for req in req_types)
                mismatch_penalty = 0.0 if is_match else 500.0

                # Incident priority weighting (high priority incidents increase weight of response time)
                severity = inc.get("severity", "low")
                priority_multiplier = 3.0 if severity == "high" else (1.5 if severity == "medium" else 1.0)

                cost[i, j] = (travel_time_min * priority_multiplier) + mismatch_penalty

        # Objective Function: Minimize total assignment cost
        objective = self.solver.Objective()
        for i in range(num_resources):
            for j in range(num_incidents):
                objective.SetCoefficient(x[i, j], float(cost[i, j]))
        objective.SetMinimization()

        # Constraint 1: Each resource is assigned to at most 1 incident
        for i in range(num_resources):
            constraint = self.solver.Constraint(0, 1, f"res_avail_{i}")
            for j in range(num_incidents):
                constraint.SetCoefficient(x[i, j], 1)

        # Constraint 2: Each incident is assigned at most 1 primary resource
        for j in range(num_incidents):
            constraint = self.solver.Constraint(0, 1, f"inc_primary_{j}")
            for i in range(num_resources):
                constraint.SetCoefficient(x[i, j], 1)

        # Solve
        status = self.solver.Solve()
        solve_time = time.time() - start_time

        assignments = {}
        if status in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
            for i in range(num_resources):
                for j in range(num_incidents):
                    if x[i, j].solution_value() > 0.5:
                        inc_id = incidents[j].get("incident_id", f"inc_{j}")
                        res_id = resources[i].get("resource_id", f"res_{i}")
                        assignments[inc_id] = {
                            "resource_id": res_id,
                            "estimated_travel_time": cost[i, j],
                            "cost": float(cost[i, j])
                        }
            status_str = "OPTIMAL" if status == pywraplp.Solver.OPTIMAL else "FEASIBLE"
            logger.info("OR-Tools optimization finished (%s). Assigned %d resources in %.3fs.",
                        status_str, len(assignments), solve_time)
        else:
            status_str = "INFEASIBLE"
            logger.warning("OR-Tools solver failed to find feasible solution.")

        return {
            "assignments": assignments,
            "objective_value": float(self.solver.Objective().Value()) if status in [0, 1] else 0.0,
            "solve_time_sec": float(solve_time),
            "status": status_str
        }

def optimize_dispatch(incidents: List[Dict[str, Any]], resources: List[Dict[str, Any]], road_graph=None) -> Dict[str, Any]:
    """Master interface contract for OR-Tools dispatch optimization."""
    opt = DispatchOptimizer()
    return opt.optimize_dispatch(incidents, resources, road_graph)
