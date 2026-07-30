"""Small HTTP API for ONNX Runtime inference."""

import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException

from api.schemas import PredictionRequest, PredictionResponse
from edge_har.inference import HARPredictor


MODEL_PATH = Path(
    os.getenv("MODEL_PATH", "artifacts/models/cnn1d_int8.onnx")
)
NORMALIZATION_PATH = Path(
    os.getenv(
        "NORMALIZATION_PATH",
        "data/processed/normalization_stats.npz",
    )
)

app = FastAPI(title="Edge HAR API", version="1.0.0")
predictor = HARPredictor(MODEL_PATH, NORMALIZATION_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_PATH.name}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> dict[str, object]:
    try:
        window = np.asarray(request.signals, dtype=np.float32)
        return predictor.predict(window)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
