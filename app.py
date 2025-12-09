from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Path to the saved model
MODEL_PATH = Path("model.joblib")

# Load model artifact
if not MODEL_PATH.exists():
    raise RuntimeError("Model file 'model.joblib' not found. Run train_model.py first.")

artifact = joblib.load(MODEL_PATH)
pipeline = artifact["model"]
FEATURE_COLUMNS = artifact["feature_columns"]
TARGET_COL = artifact["target_col"]

app = FastAPI(
    title="House Price Prediction API",
    description="Predicts SalePrice using the trained Ames housing model.",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    houses: List[Dict[str, Any]] = Field(..., description="List of houses to predict prices for.")


class PredictionResponse(BaseModel):
    predictions: List[float] = Field(..., description="Predicted SalePrice for each house.")


@app.get("/")
def root():
    return {
        "message": "House Price Prediction API is running.",
        "num_features": len(FEATURE_COLUMNS),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if len(request.houses) == 0:
        raise HTTPException(status_code=400, detail="No houses provided.")

    cleaned_records: List[Dict[str, Any]] = []
    for house in request.houses:
        data = dict(house)
        data.pop(TARGET_COL, None)
        data.pop("Id", None)
        cleaned_records.append(data)

    df = pd.DataFrame(cleaned_records)
    df = df.reindex(columns=FEATURE_COLUMNS)

    try:
        preds = pipeline.predict(df)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    preds = np.maximum(preds, 0.0)
    return PredictionResponse(predictions=preds.tolist())
