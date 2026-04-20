"""
=============================================================
 FRAUD DETECTION — FastAPI BACKEND
=============================================================
 
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import numpy as np
import joblib
import os
import time

# ─────────────────────────────────────────────────────────────
# APP SETUP
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Real-Time Fraud Detection API",
    description="""
## 🔐 Credit Card Fraud Detection System

Detects fraudulent credit card transactions in real time using
**Logistic Regression** and **Random Forest** models trained on
the Kaggle Credit Card Fraud dataset structure.

### Risk Levels
| Level  | Probability | Action               |
|--------|-------------|----------------------|
| LOW    | < 30%       | Allow transaction     |
| MEDIUM | 30–70%      | Flag for review       |
| HIGH   | > 70%       | Block / alert customer|
    """,
    version="1.0.0",
)

# Allow frontend (React/HTML) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────
# LOAD MODEL ON STARTUP
# ─────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

try:
    model         = joblib.load(os.path.join(MODEL_DIR, "fraud_model.pkl"))
    lr_model      = joblib.load(os.path.join(MODEL_DIR, "lr_model.pkl"))
    rf_model      = joblib.load(os.path.join(MODEL_DIR, "rf_model.pkl"))
    scaler        = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
    MODEL_LOADED  = True
    print("✅ All models loaded successfully.")
except Exception as e:
    MODEL_LOADED = False
    print(f"⚠️  Models not loaded: {e}")
    print("   Run `python train_model.py` first to train and save models.")


# ─────────────────────────────────────────────────────────────
# PYDANTIC SCHEMAS — Request & Response validation
# ─────────────────────────────────────────────────────────────
from pydantic import BaseModel

class TransactionInput(BaseModel):
    amount: float
    hour: int
    velocity: float
    distance: float


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    risk_level: str
    is_fraud: bool
    model_used: str
    response_time_ms: float
    explanation: str


class BatchInput(BaseModel):
    transactions: List[TransactionInput]


class BatchResponse(BaseModel):
    results: List[PredictionResponse]
    total_transactions: int
    fraud_detected: int
    processing_time_ms: float


# ─────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────
def probability_to_risk(prob: float) -> str:
    """Convert fraud probability to business-readable risk level."""
    if prob < 0.30:
        return "LOW"
    elif prob < 0.70:
        return "MEDIUM"
    else:
        return "HIGH"


def build_explanation(prob: float, risk: str, amount: float) -> str:
    """Generate a human-readable explanation for the prediction."""
    if risk == "LOW":
        return f"Transaction of ${amount:.2f} shows low fraud indicators ({prob*100:.1f}% probability). Approved."
    elif risk == "MEDIUM":
        return f"Transaction of ${amount:.2f} has moderate fraud signals ({prob*100:.1f}% probability). Manual review recommended."
    else:
        return f"ALERT: Transaction of ${amount:.2f} flagged as HIGH RISK ({prob*100:.1f}% probability). Immediate action required."

    def prepare_features(txn: TransactionInput) -> np.ndarray:
        """
    Convert simple input into model features
    """
    return np.array([[
        txn.amount,
        txn.hour,
        txn.velocity,
        txn.distance
    ]])
    # Scale Amount (index 28) and Time (index 29)
    raw[0, 28] = scaler.transform([[txn.Amount]])[0][0]
    raw[0, 29] = scaler.transform([[txn.Time]])[0][0]

    return raw


def get_model(choice: str):
    """Return the appropriate model based on user's choice."""
    if choice == "lr":
        return lr_model, "Logistic Regression"
    elif choice == "rf":
        return rf_model, "Random Forest"
    else:
        return model, "Best Model (Random Forest)"


# ─────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    """Quick liveness check — used by load balancers / k8s probes."""
    return {
        "status": "ok",
        "model_loaded": MODEL_LOADED,
        "api_version": "1.0.0"
    }


@app.get("/model/info")
def model_info():
    """Return metadata about loaded models."""
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Models not loaded. Run train_model.py first.")
    return {
        "models_available": ["best", "lr (Logistic Regression)", "rf (Random Forest)"],
        "feature_count": len(feature_names),
        "features": feature_names,
        "risk_thresholds": {
            "LOW":    "probability < 0.30",
            "MEDIUM": "0.30 ≤ probability < 0.70",
            "HIGH":   "probability ≥ 0.70"
        },
        "why_recall_matters": (
            "In fraud detection, a False Negative (missing real fraud) is far costlier "
            "than a False Positive (false alarm). We optimize for high RECALL to ensure "
            "we catch the maximum number of fraudulent transactions."
        )
    }

def prepare_features(txn):
    features = [0] * 30   # create 30 features (dummy)

    # Fill important ones
    features[28] = txn.amount   # Amount
    features[29] = txn.hour     # Time (approx)

    return [features]
@app.post("/predict", response_model=PredictionResponse)
def predict(txn: TransactionInput):

    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Models not loaded. Run train_model.py first.")

    start = time.time()

    try:
        selected_model, model_name = get_model("best")
        features = prepare_features(txn)

        # predict_proba returns [[prob_legit, prob_fraud]]
        prob_fraud = float(selected_model.predict_proba(features)[0][1])
        is_fraud   = prob_fraud >= 0.50    # threshold: flag if >50% chance of fraud
        risk_level = probability_to_risk(prob_fraud)

        elapsed_ms = (time.time() - start) * 1000

        return PredictionResponse(
            transaction_id=f"TXN-{int(time.time()*1000)}",
            fraud_probability=round(prob_fraud, 4),
            risk_level=risk_level,
            is_fraud=is_fraud,
            model_used=model_name,
            response_time_ms=round(elapsed_ms, 2),
            explanation=build_explanation(prob_fraud, risk_level, txn.amount),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchInput):
    
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Models not loaded. Run train_model.py first.")

    if len(batch.transactions) > 1000:
        raise HTTPException(status_code=400, detail="Batch limit is 1000 transactions per request.")

    start = time.time()
    results = []

    for txn in batch.transactions:
        selected_model, model_name = get_model(txn.model_choice or "best")
        features   = prepare_features(txn)
        prob_fraud = float(selected_model.predict_proba(features)[0][1])
        is_fraud   = prob_fraud >= 0.50
        risk_level = probability_to_risk(prob_fraud)

        results.append(PredictionResponse(
            transaction_id=f"TXN-{int(time.time()*1000000)}",
            fraud_probability=round(prob_fraud, 4),
            risk_level=risk_level,
            is_fraud=is_fraud,
            model_used=model_name,
            response_time_ms=0,
            explanation=build_explanation(prob_fraud, risk_level, txn.Amount),
        ))

    elapsed_ms = (time.time() - start) * 1000

    return BatchResponse(
        results=results,
        total_transactions=len(results),
        fraud_detected=sum(1 for r in results if r.is_fraud),
        processing_time_ms=round(elapsed_ms, 2),
    )
