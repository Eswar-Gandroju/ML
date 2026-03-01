# train_models.py
"""
Training script for Credit Card Fraud Detection System.
Run this once to generate all model .pkl files.
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from feature_engineering import engineer_features
from model_pipeline import train_and_save_models

MODEL_DIR = "model_store"
os.makedirs(MODEL_DIR, exist_ok=True)

# ---- Load dataset --------------------------------------------------------
print("📂 Loading dataset...")
df = pd.read_csv("data/creditcard_2023.csv")
print(f"   Shape: {df.shape}")
print(f"   Class distribution:\n{df['Class'].value_counts()}\n")

# ---- Engineer features for each row ------------------------------------
# Since training CSV doesn't have country fields, we use default India->India.
# The timezone features will have zero gap (no cross-continent flag).
# In production, these come from the UI dropdowns.
print("⚙️  Engineering features...")
feature_rows = []
for _, row in df.iterrows():
    input_dict = row.drop("Class").to_dict()
    # Rename transaction_time if needed
    if "transaction_time" not in input_dict:
        input_dict["transaction_time"] = input_dict.get("transaction_time", 12)
    engineered = engineer_features(input_dict,
                                   customer_country="India",
                                   merchant_country="India")
    feature_rows.append(engineered.iloc[0])

X = pd.DataFrame(feature_rows)
y = df["Class"].values
print(f"   Feature matrix shape: {X.shape}")
print(f"   Features: {list(X.columns)}\n")

# ---- Split & Scale ------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
print("💾 Scaler saved.\n")

# Save feature column order (critical for prediction consistency)
joblib.dump(list(X.columns), os.path.join(MODEL_DIR, "feature_columns.pkl"))

# ---- Train all models ---------------------------------------------------
results = train_and_save_models(X_train_scaled, X_test_scaled, y_train, y_test)

print("\n" + "="*50)
print("📊 FINAL AUC SUMMARY")
print("="*50)
for model_name, metrics in results.items():
    print(f"  {model_name.upper():<5} → AUC: {metrics['auc']}")
print("\n✅ All models trained and saved to model_store/")
