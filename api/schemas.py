from pydantic import BaseModel, Field
from typing import List


class PredictRequest(BaseModel):
    symptoms_text: str = Field(
        ...,
        example="Висока температура, кашель, задишка, біль у грудях"
    )


class DiseasePrediction(BaseModel):
    disease: str
    probability: float


class GroupPrediction(BaseModel):
    group: str
    probability: float
    top_3: List[DiseasePrediction]


class PredictResponse(BaseModel):
    group: str
    group_probability: float
    top_3: List[DiseasePrediction]
    top_groups: List[GroupPrediction]