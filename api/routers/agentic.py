"""
FastAPI router for GenAI / Agentic decision support summaries.
"""

from fastapi import APIRouter, HTTPException
from api.schemas import AgenticSummaryRequest, AgenticSummaryResponse
from src.agentic.decision_support import generate_decision_summary
from src.utils.logger import logger

router = APIRouter(prefix="/agentic", tags=["Agentic Decision Support"])

@router.post("/summary", response_model=AgenticSummaryResponse)
def post_agentic_summary(req: AgenticSummaryRequest):
    """Generates an operational situation assessment and strategic decision support summary."""
    try:
        summary_text = generate_decision_summary(
            scenario_name=req.scenario_name,
            parameters=req.parameters,
            prediction_metrics=req.prediction_metrics,
            simulation_metrics=req.simulation_metrics
        )
        return AgenticSummaryResponse(summary=summary_text)
    except Exception as e:
        logger.error("Error generating agentic summary: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Summary generation error: {str(e)}")
