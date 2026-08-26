"""
Production NLP pipeline: uses trained TF-IDF classifiers for incident type
classification and rule-based NER for entity extraction. Falls back gracefully
to keyword rules if no trained artifact is found.
"""

from pathlib import Path
from typing import Dict, Any

from src.nlp.ner import IncidentEntityExtractor
from src.utils.logger import logger

_entity_extractor = IncidentEntityExtractor()

# Try to load trained TF-IDF classifier
_tfidf_clf = None
_TFIDF_ARTIFACT = Path("models/nlp/tfidf_lr.joblib")

def _load_tfidf():
    global _tfidf_clf
    if _tfidf_clf is not None:
        return _tfidf_clf
    if _TFIDF_ARTIFACT.exists():
        try:
            from src.nlp.tfidf_classifier import TFIDFClassifier
            _tfidf_clf = TFIDFClassifier.load(str(_TFIDF_ARTIFACT))
            logger.info("Loaded TF-IDF NLP classifier from %s", _TFIDF_ARTIFACT)
        except Exception as e:
            logger.warning("Could not load TF-IDF classifier: %s. Using keyword fallback.", str(e))
    return _tfidf_clf


def _rule_based_incident_type(text_lower: str) -> str:
    """Keyword-rule fallback for incident type."""
    if any(w in text_lower for w in ["flood", "water", "sewer", "submerged", "inundated", "drain", "catch basin"]):
        return "flood"
    elif any(w in text_lower for w in ["fire", "smoke", "blaze", "explosion", "flame"]):
        return "fire"
    elif any(w in text_lower for w in ["collapse", "building", "structural", "debris", "facade"]):
        return "structural"
    elif any(w in text_lower for w in ["accident", "crash", "collision", "vehicle", "motorcycle"]):
        return "traffic_accident"
    return "general_emergency"


def analyze_text(text: str) -> Dict[str, Any]:
    """Master interface function to analyze unstructured incident text.

    Uses a trained TF-IDF + Logistic Regression model for incident type
    classification when a trained artifact is available. Falls back to
    keyword rules otherwise. Uses rule-based NER for entity extraction.
    """
    if not text or not isinstance(text, str):
        return {
            "incident_type": "unknown",
            "severity": "low",
            "location_entities": [],
            "resource_requirements": ["general_dispatch"],
            "vehicle_involved": False,
            "confidence": 0.0
        }

    text_lower = text.lower()

    # 1. Incident Type Classification
    clf = _load_tfidf()
    if clf is not None:
        try:
            incident_type = clf.predict([text])[0]
            probas = clf.predict_proba([text])[0]
            type_confidence = float(max(probas))
        except Exception as e:
            logger.debug("TF-IDF inference error: %s, using rule fallback.", str(e))
            incident_type = _rule_based_incident_type(text_lower)
            type_confidence = 0.75
    else:
        incident_type = _rule_based_incident_type(text_lower)
        type_confidence = 0.75

    # 2. Severity Scoring
    high_keywords = ["trapped", "casualty", "unconscious", "explosion", "submerged", "major", "severe",
                     "critical", "rescue", "stranded", "multiple injured", "collapse", "unconscious"]
    med_keywords  = ["blocked", "leak", "pothole", "delay", "overflow", "moderate", "disruption"]

    if any(w in text_lower for w in high_keywords):
        severity = "high"
        sev_conf = 0.92
    elif any(w in text_lower for w in med_keywords):
        severity = "medium"
        sev_conf = 0.84
    else:
        severity = "low"
        sev_conf = 0.76

    # Combined confidence (geometric mean of classification + severity)
    combined_confidence = float((type_confidence * sev_conf) ** 0.5)

    # 3. Entity Extraction (NER)
    extracted = _entity_extractor.extract_entities(text)

    return {
        "incident_type": incident_type,
        "severity": severity,
        "location_entities": extracted["location_entities"],
        "resource_requirements": extracted["resource_requirements"],
        "vehicle_involved": extracted["vehicle_involved"],
        "confidence": round(combined_confidence, 3)
    }
