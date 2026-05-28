"""FastAPI service that wraps the trained loan-default model.

Loads the production pipeline from disk at startup and exposes:
  - GET  /health   simple liveness check
  - POST /predict  returns default probability + classification at a threshold
"""

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "models" / "loan_default_pipeline.joblib"

# Load the pipeline ONCE at startup, not on every request.
pipeline = joblib.load(MODEL_PATH)

app = FastAPI(title="Loan Default Predictor", version="0.1.0")


class LoanApplication(BaseModel):
    """All 23 features the trained pipeline expects, in any order."""
    # numerics
    duration_months: int
    credit_amount: int
    installment_rate: int
    residence_since: int
    age_years: int
    existing_credits: int
    num_dependents: int
    credit_per_month: float
    # booleans
    has_telephone: bool
    is_foreign_worker: bool
    # categoricals (text labels from the clean layer)
    age_band: str
    checking_status: str
    credit_history: str
    purpose: str
    savings_status: str
    employment_since: str
    sex: str
    marital_status: str
    other_debtors: str
    property_type: str
    other_installment_plans: str
    housing: str
    job: str


class PredictionResponse(BaseModel):
    default_probability: float
    predicted_default: int
    threshold: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.post("/predict", response_model=PredictionResponse)
def predict(application: LoanApplication, threshold: float = 0.5):
    df = pd.DataFrame([application.model_dump()])
    df[["has_telephone", "is_foreign_worker"]] = df[["has_telephone", "is_foreign_worker"]].astype(int)
    proba = float(pipeline.predict_proba(df)[0, 1])
    return PredictionResponse(
        default_probability=round(proba, 4),
        predicted_default=int(proba >= threshold),
        threshold=threshold,
    )
