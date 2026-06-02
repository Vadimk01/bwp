from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class PredictRequest(BaseModel):
    symptoms_text: str


class DiseasePrediction(BaseModel):
    disease: str
    probability: float


class DiseaseGroupResult(BaseModel):
    group: str
    probability: float
    disease_model: Optional[str] = None
    disease_model_mode: Optional[str] = None
    disease_model_metrics: Optional[Dict[str, Any]] = None
    top_3: List[DiseasePrediction]


class PredictResponse(BaseModel):
    group: str
    group_probability: float
    group_model: Optional[str] = None
    group_model_mode: Optional[str] = None
    group_model_metrics: Optional[Dict[str, Any]] = None
    top_3: List[DiseasePrediction]
    top_groups: List[DiseaseGroupResult]
    disclaimer: Optional[str] = None
