from functools import lru_cache
from typing import Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference import FraudPredictor
from src.features import RAW_FEATURES

app = FastAPI(
    title="Intelligent Financial Fraud Detection API",
    description="Educational fraud-risk scoring API. Not for real financial decisions.",
    version="1.0.0"
)

class Transaction(BaseModel):
    Time: float = Field(..., description="Seconds elapsed from first transaction in dataset")
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float
    Amount: float = Field(..., ge=0)

@lru_cache
def get_predictor():
    return FraudPredictor()

@app.get("/")
def home():
    return {"message": "Fraud Detection API is running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(transaction: Transaction):
    try:
        predictor = get_predictor()
        return predictor.predict(transaction.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
