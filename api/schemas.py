from typing import List, Dict, Any, Optional
from pydantic import BaseModel

class TextAnalysisRequest(BaseModel):
    text: str

class TextAnalysisResponse(BaseModel):
    incident_type: str
    severity: str
    location_entities: List[str]
    resource_requirements: List[str]
    vehicle_involved: bool
    confidence: float

class ImageAnalysisRequest(BaseModel):
    image_path: str

class ImageAnalysisResponse(BaseModel):
    damage_probability: float
    flood_probability: float
    affected_area_pct: float
    confidence: float
    latitude: float
    longitude: float
    is_flood_detected: bool

class DispatchOptimizeRequest(BaseModel):
    incidents: List[Dict[str, Any]]
    resources: List[Dict[str, Any]]

class SimulationRequest(BaseModel):
    scenario_name: str = "flash_flood"
    duration_hours: int = 24
    modifications: Optional[Dict[str, Any]] = None

class PredictionRequest(BaseModel):
    zone_id: int = 1
    timestamp: Optional[str] = None
    features: Optional[Dict[str, Any]] = None
    model_name: Optional[str] = "random_forest"

class RiskPredictionResponse(BaseModel):
    zone_id: int
    risk_category: str
    risk_class: int
    confidence: float
    probabilities: Dict[str, float]
    model_name: str
    model_version: str = "v1.0"
    explanation: Dict[str, Any]

class DemandPredictionResponse(BaseModel):
    zone_id: int
    predicted_demand_1h: float
    risk_level: str
    confidence: float
    model_name: str
    model_version: str = "v1.0"
    explanation: Dict[str, Any]

class AgenticSummaryRequest(BaseModel):
    scenario_name: str
    parameters: Dict[str, Any]
    prediction_metrics: Dict[str, Any]
    simulation_metrics: Dict[str, Any]

class AgenticSummaryResponse(BaseModel):
    summary: str


