import os
import yaml
from typing import Dict, Any
from src.utils.config import get_config
from src.utils.logger import logger

class ScenarioEngine:
    """Manages disaster scenario configurations (Flash Flood, Major Fire, Mass Casualty, Multi-Disaster)."""

    @staticmethod
    def load_scenario(scenario_name: str) -> Dict[str, Any]:
        """Loads scenario configuration YAML file by name."""
        filename_map = {
            "flash_flood": "flash_flood.yaml",
            "major_fire": "major_fire.yaml",
            "mass_casualty": "mass_casualty.yaml",
            "multi_disaster": "multi_disaster.yaml"
        }
        
        normalized = scenario_name.lower().replace(" ", "_").replace("-", "_")
        if normalized == "mass_casualty_event":
            normalized = "mass_casualty"
        filename = filename_map.get(normalized, f"{normalized}.yaml")
        path = os.path.join("configs/scenarios", filename)

        if not os.path.exists(path):
            logger.warning("Scenario config %s not found. Returning default flash flood scenario.", path)
            return {
                "name": "Flash Flood Default",
                "rainfall_multiplier": 2.5,
                "incident_multiplier": 2.0,
                "hospital_capacity": 0.80,
                "resource_availability_pct": 0.75
            }

        with open(path, "r") as f:
            config = yaml.safe_load(f)
            
        logger.info("Loaded scenario configuration: %s", config.get("name", scenario_name))
        return config
