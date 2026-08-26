import re
from typing import Dict, Any, List
from src.utils.logger import logger

class IncidentEntityExtractor:
    """Rule-based and regex entity extractor for incident locations and resource requirements."""

    def __init__(self):
        # Known location keywords
        self.location_keywords = [
            "bridge", "tunnel", "avenue", "street", "st", "ave", "highway", "expressway",
            "boulevard", "parkway", "intersection", "underpass", "overpass", "square", "plaza", "subway"
        ]
        # Known resource requirement keywords
        self.resource_keywords = {
            "rescue": ["trapped", "rescue", "stranded", "person in water", "submerged"],
            "fire": ["fire", "smoke", "explosion", "blaze", "hazmat", "chemical"],
            "medical": ["injured", "casualty", "unconscious", "medical", "ambulance", "paramedic"],
            "maintenance": ["clogged", "backup", "pothole", "downed tree", "debris", "utility"]
        }

    def extract_entities(self, text: str) -> Dict[str, Any]:
        """Extracts location entities and required resource types from unstructured incident text."""
        if not text or not isinstance(text, str):
            return {"location_entities": [], "resource_requirements": [], "vehicle_involved": False}

        text_lower = text.lower()

        # 1. Location Entity Extraction
        locations = []
        words = text_lower.split()
        for i, word in enumerate(words):
            clean_word = re.sub(r"[^\w\s]", "", word)
            if clean_word in self.location_keywords:
                # Capture phrase context (e.g. "near the bridge", "5th avenue")
                start_idx = max(0, i - 2)
                end_idx = min(len(words), i + 2)
                locations.append(" ".join(words[start_idx:end_idx]))

        # 2. Resource Requirements Extraction
        required_resources = []
        for resource_type, keywords in self.resource_keywords.items():
            if any(kw in text_lower for kw in keywords):
                required_resources.append(resource_type)

        # 3. Vehicle Involvement
        vehicle_words = ["vehicle", "car", "truck", "bus", "auto", "automobile", "van"]
        vehicle_involved = any(vw in text_lower for vw in vehicle_words)

        return {
            "location_entities": list(set(locations)),
            "resource_requirements": required_resources if required_resources else ["general_dispatch"],
            "vehicle_involved": vehicle_involved
        }
