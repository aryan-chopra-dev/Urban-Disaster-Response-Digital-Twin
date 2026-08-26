import datetime
from fastapi import APIRouter, HTTPException
from api.schemas import PredictionRequest, RiskPredictionResponse, DemandPredictionResponse
from src.models.inference import predict_risk, predict_demand
from src.data.feature_store import get_features
from src.utils.logger import logger

router = APIRouter(prefix="/predict", tags=["Predictive Intelligence"])

def _resolve_features(req: PredictionRequest) -> dict:
    """Extracts features from request or queries feature store."""
    if req.features:
        features = dict(req.features)
        features["zone_id"] = req.zone_id
        return features

    # Query feature store if timestamp is provided
    if req.timestamp:
        try:
            ts = datetime.datetime.fromisoformat(req.timestamp.replace("Z", "+00:00"))
            feat_series = get_features(req.zone_id, ts)
            if not feat_series.empty:
                return feat_series.to_dict()
        except Exception as e:
            logger.debug("Failed parsing timestamp or querying features: %s", str(e))

    # Baseline situational features
    return {
        "zone_id": req.zone_id,
        "temperature": 15.0,
        "precipitation_1h": 0.0,
        "incident_count": 0,
        "mobility_density": 1.0,
        "road_density": 1.0,
        "intersection_count": 10
    }

@router.post("/risk", response_model=RiskPredictionResponse)
def predict_zone_risk(req: PredictionRequest):
    """Predicts zone risk classification (Low, Medium, High) using real trained model artifacts."""
    try:
        features = _resolve_features(req)
        model_name = req.model_name or "random_forest"
        res = predict_risk(features=features, model_name=model_name)
        return RiskPredictionResponse(**res)
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except Exception as e:
        logger.error("Error during risk prediction: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@router.post("/demand", response_model=DemandPredictionResponse)
def predict_zone_demand(req: PredictionRequest):
    """Predicts future incident demand and risk level for a given zone using real trained regression artifacts."""
    try:
        features = _resolve_features(req)
        model_name = req.model_name or "random_forest"
        res = predict_demand(features=features, model_name=model_name)
        return DemandPredictionResponse(**res)
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except Exception as e:
        logger.error("Error during demand prediction: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

