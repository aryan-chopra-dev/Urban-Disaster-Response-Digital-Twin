from fastapi import APIRouter
from api.schemas import ImageAnalysisRequest, ImageAnalysisResponse
from src.vision.cv_pipeline import analyze_image

router = APIRouter(prefix="/analyze", tags=["Multimodal Intelligence"])

@router.post("/image", response_model=ImageAnalysisResponse)
def analyze_disaster_image(req: ImageAnalysisRequest):
    """Analyzes aerial or satellite disaster imagery for flood and damage detection."""
    res = analyze_image(req.image_path)
    return ImageAnalysisResponse(**res)
