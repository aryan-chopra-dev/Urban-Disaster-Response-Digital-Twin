import numpy as np
from typing import List, Dict, Any, Tuple

def nearest_resource_baseline(incident_loc: Tuple[float, float], resources: List[Dict[str, Any]], k: int = 5) -> List[Dict[str, Any]]:
    """Baselines 1: Ranks resources based strictly on Euclidean proximity to incident."""
    lat, lon = incident_loc
    scored = []
    for r in resources:
        if not r.get("available", True):
            continue
        rlat, rlon = r.get("latitude", lat), r.get("longitude", lon)
        dist = np.sqrt((lat - rlat)**2 + (lon - rlon)**2)
        r_copy = r.copy()
        r_copy["baseline_score"] = float(-dist)
        r_copy["estimated_time_min"] = float(dist * 60.0) # crude conversion
        scored.append(r_copy)

    scored.sort(key=lambda x: x["baseline_score"], reverse=True)
    return scored[:k]

def shortest_eta_baseline(incident_loc: Tuple[float, float], resources: List[Dict[str, Any]], road_graph=None, k: int = 5) -> List[Dict[str, Any]]:
    """Baselines 2: Ranks resources based on estimated travel time (ETA)."""
    scored = nearest_resource_baseline(incident_loc, resources, k=len(resources))
    # ETA baseline sorts by travel time
    scored.sort(key=lambda x: x["estimated_time_min"])
    return scored[:k]
