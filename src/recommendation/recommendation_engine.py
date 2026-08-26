from typing import List, Dict, Any
from src.recommendation.resource_ranker import ResourceRanker

_ranker = ResourceRanker()

def recommend_resources(incident: Dict[str, Any], available_resources: List[Dict[str, Any]], k: int = 5) -> List[Dict[str, Any]]:
    """Master interface contract for resource recommendation."""
    if not available_resources:
        return []
    return _ranker.rank_resources(incident, available_resources, k=k)
