"""Request and response models for the inference API."""

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    signals: list[list[float]] = Field(
        description="One raw sensor window with shape (128, 6)."
    )


class PredictionResponse(BaseModel):
    activity_id: int
    activity_name: str
    confidence: float
    probabilities: list[float]
