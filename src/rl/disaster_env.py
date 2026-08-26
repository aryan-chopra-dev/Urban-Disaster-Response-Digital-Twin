import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Any, Tuple
from src.utils.logger import logger

class DisasterEnv(gym.Env):
    """Custom Gymnasium environment for sequential urban disaster response resource management."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, num_zones: int = 16, num_resources: int = 10, max_steps: int = 24):
        super().__init__()
        self.num_zones = num_zones
        self.num_resources = num_resources
        self.max_steps = max_steps
        self.current_step = 0

        # Action Space: Discrete(num_resources * num_zones)
        # Action index maps to: (resource_id, target_zone_id)
        self.action_space = spaces.Discrete(self.num_resources * self.num_zones)

        # Observation Space: Box feature vector containing zone risks, active incidents, resource locations, and weather
        # 16 zone risks + 16 incident counts + 10 resource positions + 1 weather precipitation = 43 features
        obs_dim = self.num_zones * 2 + self.num_resources + 1
        self.observation_space = spaces.Box(low=0.0, high=100.0, shape=(obs_dim,), dtype=np.float32)

        # Internal state
        self.state = None
        self.resource_positions = None
        self.zone_incidents = None
        self.zone_risks = None
        self.precipitation = 0.0

    def _get_obs(self) -> np.ndarray:
        obs = np.concatenate([
            self.zone_risks,
            self.zone_incidents,
            self.resource_positions,
            [self.precipitation]
        ]).astype(np.float32)
        return obs

    def reset(self, seed: int = None, options: Dict[str, Any] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self.current_step = 0
        
        np.random.seed(seed or 42)
        self.zone_risks = np.random.uniform(0.0, 1.0, self.num_zones)
        self.zone_incidents = np.random.poisson(lam=1.5, size=self.num_zones).astype(np.float32)
        self.resource_positions = np.random.randint(0, self.num_zones, size=self.num_resources).astype(np.float32)
        self.precipitation = float(np.random.choice([0.0, 2.0, 10.0], p=[0.7, 0.2, 0.1]))

        obs = self._get_obs()
        info = {
            "step": self.current_step,
            "resolved_incidents": 0,
            "unresolved_incidents": int(np.sum(self.zone_incidents))
        }
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.current_step += 1
        
        # Decode action into resource_id and target_zone
        resource_id = action // self.num_zones
        target_zone = action % self.num_zones

        # Calculate dispatch effect
        current_zone = int(self.resource_positions[resource_id])
        travel_distance = abs(current_zone - target_zone)
        travel_cost = travel_distance * 0.5

        # Move resource to target zone
        self.resource_positions[resource_id] = float(target_zone)

        # Resolve incident at target zone if present
        resolved = 0
        if self.zone_incidents[target_zone] > 0:
            self.zone_incidents[target_zone] -= 1
            resolved = 1

        # Environment dynamics (new incidents arrive according to risks)
        new_incidents = np.random.poisson(lam=self.zone_risks * 0.5)
        self.zone_incidents += new_incidents

        # Compute Reward components according to PRD specification
        # Reward = +resolved_incidents - response_time - unresolved_incidents - travel_cost - risk_exposure
        unresolved_count = float(np.sum(self.zone_incidents))
        risk_exposure = float(np.sum(self.zone_risks * self.zone_incidents))
        response_time = float(travel_distance * 3.0)

        reward = (
            + 10.0 * resolved
            - 0.5 * response_time
            - 1.0 * unresolved_count
            - 0.2 * travel_cost
            - 0.5 * risk_exposure
            + 1.0 # utilization bonus
        )

        terminated = bool(self.current_step >= self.max_steps)
        truncated = False

        obs = self._get_obs()
        info = {
            "step": self.current_step,
            "resolved": resolved,
            "unresolved": unresolved_count,
            "travel_cost": travel_cost,
            "risk_exposure": risk_exposure,
            "reward_breakdown": {
                "resolved_bonus": 10.0 * resolved,
                "response_penalty": -0.5 * response_time,
                "unresolved_penalty": -1.0 * unresolved_count,
                "travel_penalty": -0.2 * travel_cost
            }
        }

        return obs, float(reward), terminated, truncated, info

    def render(self) -> None:
        logger.info("Step %d | Active Incidents: %d | Mean Zone Risk: %.2f",
                    self.current_step, int(np.sum(self.zone_incidents)), float(np.mean(self.zone_risks)))
