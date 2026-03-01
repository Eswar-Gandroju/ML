# model_pipeline.py
"""
Model Pipeline — Credit Card Fraud Detection

Why these 4 models?
-------------------
1. Random Forest     — Ensemble of decision trees; handles imbalanced data well,
                       robust to outliers. (Baseline in most fraud detection papers)

2. XGBoost           — Gradient boosting; typically best performer on tabular data.
                       Used in winning Kaggle fraud solutions.

3. Logistic Regression — Simple, interpretable baseline. Useful to explain decisions 
                         to non-technical stakeholders (e.g., bank compliance teams).
                         (Reference: Bhattacharyya et al., 2011)

4. MLP Neural Network — Captures non-linear feature interactions that tree models 
                        may miss, especially with timezone + location combos.
                        (Reference: Fiore et al., 2019 - "Using GAN for fraud detection")

Research References:
  - Dal Pozzolo et al. (2015) IEEE SSCI — time-based features + RF
  - Bhattacharyya et al. (2011) Decision Support Systems — LR vs RF comparison  
  - Fiore et al. (2019) — Neural networks for fraud detection
"""

import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

MODEL_DIR = "model_store"

def train_and_save_models(X_train, X_test, y_train, y_test):
    """
    Train 4 models, evaluate, and save to disk.
    Returns a dict of evaluation metrics per model.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    models = {
        "rf": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",   # handles class imbalance
            random_state=42
        ),
        "xgb": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),  # handles imbalance
            eval_metric="logloss",
            random_state=42,
            verbosity=0
        ),
        "lr": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=0.1,
            random_state=42
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            max_iter=300,
            early_stopping=True,
            random_state=42
        ),
    }

    results = {}
    for name, model in models.items():
        print(f"\n🔄 Training {name.upper()}...")
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        auc     = roc_auc_score(y_test, y_proba)

        results[name] = {
            "auc":    round(auc, 4),
            "report": classification_report(y_test, y_pred)
        }
        print(f"  ✅ {name.upper()} — AUC: {auc:.4f}")
        print(results[name]["report"])

        joblib.dump(model, os.path.join(MODEL_DIR, f"{name}_model.pkl"))
        print(f"  💾 Saved: model_store/{name}_model.pkl")

    return results
