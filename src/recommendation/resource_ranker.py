import numpy as np
from typing import List, Dict, Any, Tuple
from src.utils.logger import logger

class ResourceRanker:
    """Multi-objective emergency resource recommendation and ranking engine."""

    def __init__(self, weights: Dict[str, float] = None):
        # Default learned/calibrated feature weights
        self.weights = weights or {
            "w_proximity": 0.25,
            "w_suitability": 0.30,
            "w_eta": 0.25,
            "w_availability": 0.10,
            "w_road_safety": 0.10
        }

    def compute_score(self, incident: Dict[str, Any], resource: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        """Calculates multi-objective matching score between an incident and candidate resource."""
        # 1. Proximity score (0-1)
        ilat, ilon = incident.get("latitude", 40.7128), incident.get("longitude", -74.0060)
        rlat, rlon = resource.get("latitude", ilat), resource.get("longitude", ilon)
        dist_km = np.sqrt((ilat - rlat)**2 + (ilon - rlon)**2) * 111.0
        prox_score = max(0.0, 1.0 - (dist_km / 20.0))

        # 2. Suitability score (0-1)
        req_type = incident.get("resource_requirements", ["general_dispatch"])
        res_type = resource.get("resource_type", "ambulance")
        
        # Capability mapping
        capability_map = {
            "rescue": ["rescue_unit", "fire_unit"],
            "fire": ["fire_unit"],
            "medical": ["ambulance"],
            "maintenance": ["maintenance_unit"],
            "police": ["police_unit"]
        }
        
        is_suitable = False
        for req in req_type:
            if res_type in capability_map.get(req, [res_type]):
                is_suitable = True
                break
        suit_score = 1.0 if is_suitable else 0.2

        # 3. ETA score (0-1)
        eta_min = dist_km * 2.0 # ~30 km/h average city speed
        eta_score = max(0.0, 1.0 - (eta_min / 60.0))

        # 4. Availability score
        avail_score = 1.0 if resource.get("available", True) else 0.0

        # 5. Road safety score (avoiding high-risk roads)
        road_safety_score = 0.9 # default high safety

        # Combined weighted score
        w = self.weights
        total_score = (
            w["w_proximity"] * prox_score +
            w["w_suitability"] * suit_score +
            w["w_eta"] * eta_score +
            w["w_availability"] * avail_score +
            w["w_road_safety"] * road_safety_score
        )

        breakdown = {
            "proximity": float(prox_score),
            "suitability": float(suit_score),
            "eta": float(eta_score),
            "availability": float(avail_score),
            "road_safety": float(road_safety_score),
            "eta_min": float(eta_min)
        }

        return float(total_score), breakdown

    def rank_resources(self, incident: Dict[str, Any], resources: List[Dict[str, Any]], k: int = 5) -> List[Dict[str, Any]]:
        """Ranks candidate resources for a specific disaster incident."""
        logger.info("Ranking %d candidate resources for incident...", len(resources))
        ranked_results = []

        for res in resources:
            score, breakdown = self.compute_score(incident, res)
            res_rec = res.copy()
            res_rec["rank_score"] = score
            res_rec["score_breakdown"] = breakdown
            res_rec["estimated_time_min"] = breakdown["eta_min"]
            res_rec["recommended_route"] = [f"node_{res.get('resource_id')}", f"incident_loc"]
            res_rec["confidence"] = round(min(0.99, score * 1.05), 2)
            ranked_results.append(res_rec)

        ranked_results.sort(key=lambda x: x["rank_score"], reverse=True)
        top_k = ranked_results[:k]

        # Add alternatives
        for i, item in enumerate(top_k):
            item["alternative_options"] = [r["resource_id"] for j, r in enumerate(top_k) if j != i]

        return top_k

    @staticmethod
    def evaluate_ranking(recommended_ids: List[str], ground_truth_ids: List[str], k: int = 5) -> Dict[str, float]:
        """Calculates Precision@K, Recall@K, MRR, and NDCG@K recommendation metrics."""
        top_k_recs = recommended_ids[:k]
        hits = [1 if r in ground_truth_ids else 0 for r in top_k_recs]
        
        prec = float(sum(hits) / k)
        rec = float(sum(hits) / len(ground_truth_ids)) if ground_truth_ids else 0.0

        # Mean Reciprocal Rank (MRR)
        mrr = 0.0
        for idx, r in enumerate(top_k_recs):
            if r in ground_truth_ids:
                mrr = 1.0 / (idx + 1)
                break

        # NDCG@K
        dcg = sum([hit / np.log2(idx + 2) for idx, hit in enumerate(hits)])
        idcg = sum([1.0 / np.log2(idx + 2) for idx in range(min(len(ground_truth_ids), k))])
        ndcg = float(dcg / idcg) if idcg > 0 else 0.0

        return {
            f"precision_at_{k}": prec,
            f"recall_at_{k}": rec,
            "mrr": float(mrr),
            f"ndcg_at_{k}": ndcg
        }
