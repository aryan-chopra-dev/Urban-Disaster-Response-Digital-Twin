from fastapi import APIRouter
from api.schemas import TextAnalysisRequest, TextAnalysisResponse
from src.nlp.nlp_pipeline import analyze_text

router = APIRouter(prefix="/analyze", tags=["Multimodal Intelligence"])

@router.post("/text", response_model=TextAnalysisResponse)
def analyze_incident_text(req: TextAnalysisRequest):
    """Analyzes unstructured 311 incident text to extract type, severity, locations, and resource requirements."""
    res = analyze_text(req.text)
    return TextAnalysisResponse(**res)
