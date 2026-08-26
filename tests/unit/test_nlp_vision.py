import pytest
from src.nlp.nlp_pipeline import analyze_text
from src.vision.cv_pipeline import analyze_image

def test_nlp_pipeline():
    sample_text = "Heavy street flooding near the bridge. Catch basin clogged."
    res = analyze_text(sample_text)
    
    assert res["incident_type"] == "flood"
    assert res["severity"] in ["high", "medium", "low"]
    assert "bridge" in " ".join(res["location_entities"])
    assert res["confidence"] > 0.0

def test_cv_pipeline():
    res = analyze_image("non_existent_image.jpg")
    assert "flood_probability" in res
    assert "damage_probability" in res
    assert res["confidence"] > 0.0
