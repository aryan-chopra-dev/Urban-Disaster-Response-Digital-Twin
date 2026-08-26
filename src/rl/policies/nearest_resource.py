import numpy as np

class NearestResourcePolicy:
    """Policy 1: Heuristic policy assigning nearest available resource to highest risk zone with active incidents."""

    def select_action(self, obs: np.ndarray, num_zones: int = 16, num_resources: int = 10) -> int:
        zone_risks = obs[:num_zones]
        zone_incidents = obs[num_zones:2*num_zones]
        resource_positions = obs[2*num_zones:2*num_zones+num_resources]

        # Find zone with highest incidents/risk
        candidate_zones = np.where(zone_incidents > 0)[0]
        if len(candidate_zones) == 0:
            target_zone = int(np.argmax(zone_risks))
        else:
            target_zone = int(candidate_zones[np.argmax(zone_risks[candidate_zones])])

        # Pick nearest resource to target zone
        distances = np.abs(resource_positions - target_zone)
        best_resource = int(np.argmin(distances))

        # Encode action: resource_id * num_zones + target_zone
        return best_resource * num_zones + target_zone
