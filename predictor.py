# predictor.py
"""
Prediction module — loads all 4 models and returns ensemble result.
"""

import joblib
import numpy as np

# Load all models and scaler
rf_model  = joblib.load("model_store/rf_model.pkl")
xgb_model = joblib.load("model_store/xgb_model.pkl")
lr_model  = joblib.load("model_store/lr_model.pkl")
mlp_model = joblib.load("model_store/mlp_model.pkl")
scaler    = joblib.load("model_store/scaler.pkl")

MODELS = {
    "Random Forest":       rf_model,
    "XGBoost":             xgb_model,
    "Logistic Regression": lr_model,
    "Neural Network (MLP)": mlp_model,
}

def predict_transaction(X):
    """
    Run all 4 models and return ensemble prediction.

    Decision thresholds:
      > 0.7 → FRAUD   (block transaction)
      > 0.4 → REVIEW  (flag for manual check)
      ≤ 0.4 → SAFE    (approve)
    """
    X_scaled = scaler.transform(X)

    probs = {}
    for name, model in MODELS.items():
        probs[name] = float(model.predict_proba(X_scaled)[0][1])

    avg_prob = float(np.mean(list(probs.values())))

    if avg_prob > 0.7:
        decision = "FRAUD"
    elif avg_prob > 0.4:
        decision = "REVIEW"
    else:
        decision = "SAFE"

    # Model agreement = how close all models are to each other
    prob_values = list(probs.values())
    agreement   = 1 - (max(prob_values) - min(prob_values))

    return {
        "decision":         decision,
        "risk_score":       avg_prob,
        "model_probs":      probs,          # individual model probabilities
        "model_agreement":  round(agreement, 3),
        "confidence":       round(agreement, 3),
    }
