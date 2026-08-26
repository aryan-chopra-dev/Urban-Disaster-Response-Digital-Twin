from fastapi import APIRouter
from typing import Dict, Any
from api.schemas import DispatchOptimizeRequest, SimulationRequest
from src.optimization.dispatch_optimizer import optimize_dispatch
from src.simulation.scenario_engine import ScenarioEngine
from src.simulation.city_simulator import CitySimulator
from src.simulation.counterfactual import run_counterfactual_analysis

router = APIRouter(prefix="/simulate", tags=["Prescriptive Intelligence"])

@router.post("/optimize")
def run_dispatch_optimization(req: DispatchOptimizeRequest):
    """Solves optimal emergency resource allocation using OR-Tools."""
    return optimize_dispatch(req.incidents, req.resources)

@router.post("/scenario")
def run_scenario_simulation(req: SimulationRequest):
    """Simulates city state dynamics under specified disaster scenario."""
    config = ScenarioEngine.load_scenario(req.scenario_name)
    if req.modifications:
        config.update(req.modifications)

    sim = CitySimulator(scenario_config=config, seed=42)
    res = sim.run_simulation(duration_hours=req.duration_hours)
    return res

@router.post("/counterfactual")
def run_counterfactual(req: SimulationRequest):
    """Runs counterfactual baseline vs modified scenario comparison."""
    base_config = ScenarioEngine.load_scenario(req.scenario_name)
    mods = req.modifications or {"rainfall_pct_change": 30.0, "resources_pct_change": -20.0}
    return run_counterfactual_analysis(base_config, mods, duration_hours=req.duration_hours)
