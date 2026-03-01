# app.py
"""
Credit Card Fraud Detection Dashboard
Streamlit UI with timezone-aware location analysis and 4-model ensemble.

Research References shown in the About tab:
  1. Dal Pozzolo et al. (2015) - IEEE SSCI - Time + RF features
  2. Bhattacharyya et al. (2011) - Decision Support Systems - LR vs RF
  3. Fiore et al. (2019) - Neural Networks for fraud detection
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
from feature_engineering import engineer_features, compute_timezone_mismatch, TIMEZONE_OFFSETS

# ---- Load assets ---------------------------------------------------------
rf_model  = joblib.load("model_store/rf_model.pkl")
xgb_model = joblib.load("model_store/xgb_model.pkl")
lr_model  = joblib.load("model_store/lr_model.pkl")
mlp_model = joblib.load("model_store/mlp_model.pkl")
scaler    = joblib.load("model_store/scaler.pkl")

MODELS = {
    "Random Forest":        rf_model,
    "XGBoost":              xgb_model,
    "Logistic Regression":  lr_model,
    "Neural Network (MLP)": mlp_model,
}

# ---- Page config ---------------------------------------------------------
st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")
st.title("💳 Credit Card Fraud Detection System")
st.markdown("Real-time fraud analysis using a 4-model ensemble with timezone-aware location intelligence.")

# ---- Tabs ----------------------------------------------------------------
tab_predict, tab_about = st.tabs(["🔍 Analyze Transaction", "📚 About & Research"])

# ==========================================================================
# TAB 1 — PREDICTION
# ==========================================================================
with tab_predict:

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("💰 Transaction Details")
        amount               = st.number_input("Transaction Amount ($)", min_value=0.0, value=50.0)
        avg_spend            = st.number_input("Customer's Average Spend ($)", min_value=0.0, value=50.0)
        transaction_time_utc = st.slider("Transaction Time (UTC Hour, 0–23)", 0, 23, 12,
                                          help="Enter the raw UTC time of the transaction.")
        failed_attempts      = st.number_input("Failed PIN/Auth Attempts", min_value=0, value=0)
        transaction_velocity = st.number_input("Transactions in Last Hour", min_value=0, value=1)

    with col2:
        st.subheader("🌍 Location & Timezone")
        st.info(
            "**Why this matters:** A transaction at 3 AM UTC is 8:30 AM in India but "
            "10 PM in USA (EST). The same raw hour has very different fraud implications "
            "depending on where the customer and merchant are located."
        )
        country_options   = list(TIMEZONE_OFFSETS.keys())
        customer_country  = st.selectbox("Customer's Home Country", country_options,
                                          index=country_options.index("India"))
        merchant_country  = st.selectbox("Merchant's Country", country_options,
                                          index=country_options.index("India"))
        location_distance = st.number_input("Distance from Customer's Home (km)", min_value=0.0, value=10.0)

    # ---- Timezone preview panel ------------------------------------------
    tz_info = compute_timezone_mismatch(transaction_time_utc, customer_country, merchant_country)

    st.markdown("---")
    st.subheader("🕐 Timezone Analysis (Live Preview)")
    tz_cols = st.columns(4)
    tz_cols[0].metric("Customer Local Time",
                       f"{int(tz_info['customer_local_hour']):02d}:00 ({customer_country})",
                       delta="⚠️ Odd Hours!" if tz_info["customer_odd_hour"] else "✅ Normal Hours",
                       delta_color="inverse" if tz_info["customer_odd_hour"] else "normal")
    tz_cols[1].metric("Merchant Local Time",
                       f"{int(tz_info['merchant_local_hour']):02d}:00 ({merchant_country})",
                       delta="⚠️ Odd Hours!" if tz_info["merchant_odd_hour"] else "✅ Normal Hours",
                       delta_color="inverse" if tz_info["merchant_odd_hour"] else "normal")
    tz_cols[2].metric("Timezone Gap", f"{tz_info['timezone_gap_hours']:.1f} hrs")
    tz_cols[3].metric("Cross-Continent?",
                       "YES 🚨" if tz_info["cross_continent_flag"] else "NO ✅",
                       delta="High Risk" if tz_info["cross_continent_flag"] else None,
                       delta_color="inverse" if tz_info["cross_continent_flag"] else "normal")

    st.markdown("---")

    # ---- Predict button --------------------------------------------------
    if st.button("🔎 Analyze Transaction", type="primary"):

        input_dict = {
            "amount":               amount,
            "avg_spend":            avg_spend,
            "transaction_time":     transaction_time_utc,
            "location_distance":    location_distance,
            "failed_attempts":      failed_attempts,
            "transaction_velocity": transaction_velocity,
        }

        X_input  = engineer_features(input_dict, customer_country, merchant_country)
        X_scaled = scaler.transform(X_input)

        # Get predictions from all 4 models
        model_probs = {}
        for name, model in MODELS.items():
            model_probs[name] = float(model.predict_proba(X_scaled)[0][1])

        avg_prob = float(np.mean(list(model_probs.values())))

        if avg_prob > 0.7:
            decision, color, emoji = "FRAUD",  "#e74c3c", "🚨"
        elif avg_prob > 0.4:
            decision, color, emoji = "REVIEW", "#f39c12", "⚠️"
        else:
            decision, color, emoji = "SAFE",   "#2ecc71", "✅"

        # ---- Decision Banner
        st.markdown(
            f"<h1 style='text-align:center; color:{color}; padding:20px; "
            f"border:3px solid {color}; border-radius:10px;'>"
            f"{emoji} {decision}</h1>",
            unsafe_allow_html=True
        )
        st.write(f"**Ensemble Fraud Probability: {avg_prob*100:.2f}%**")

        r1, r2 = st.columns(2)

        # ---- Gauge Chart
        with r1:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=avg_prob * 100,
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": color},
                    "steps": [
                        {"range": [0,  40], "color": "#2ecc71"},
                        {"range": [40, 70], "color": "#f39c12"},
                        {"range": [70,100], "color": "#e74c3c"},
                    ],
                },
                title={"text": "Fraud Risk Score (%)"},
            ))
            st.plotly_chart(fig_gauge, use_container_width=True)

        # ---- Model Comparison Bar Chart
        with r2:
            prob_df = pd.DataFrame({
                "Model": list(model_probs.keys()),
                "Fraud Probability (%)": [v * 100 for v in model_probs.values()]
            })
            fig_bar = px.bar(
                prob_df, x="Model", y="Fraud Probability (%)",
                color="Fraud Probability (%)",
                color_continuous_scale=["green", "orange", "red"],
                range_color=[0, 100],
                title="Per-Model Fraud Probability",
                text_auto=".1f"
            )
            fig_bar.update_layout(showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)

        # ---- Feature Summary Table
        st.subheader("📋 Transaction Summary")
        summary_data = {
            "Feature": [
                "Transaction Amount", "Avg Spend", "Amount Increase %",
                "UTC Hour", f"Customer Local Hour ({customer_country})",
                f"Merchant Local Hour ({merchant_country})",
                "Timezone Gap (hrs)", "Cross-Continent?",
                "Distance from Home (km)", "Failed Attempts", "Tx Velocity/hr"
            ],
            "Value": [
                f"${amount:.2f}", f"${avg_spend:.2f}",
                f"{((amount - avg_spend) / (avg_spend + 1)) * 100:.1f}%",
                f"{transaction_time_utc}:00 UTC",
                f"{int(tz_info['customer_local_hour']):02d}:00",
                f"{int(tz_info['merchant_local_hour']):02d}:00",
                f"{tz_info['timezone_gap_hours']:.1f}",
                "Yes 🚨" if tz_info["cross_continent_flag"] else "No ✅",
                f"{location_distance:.1f} km",
                int(failed_attempts),
                int(transaction_velocity)
            ],
            "Risk Signal": [
                "⚠️ High" if amount > avg_spend * 3 else "✅ Normal",
                "—",
                "⚠️ Spike" if amount > avg_spend * 3 else "✅ Normal",
                "—",
                "🚨 Odd Hours" if tz_info["customer_odd_hour"] else "✅ Normal",
                "⚠️ Off Hours" if tz_info["merchant_odd_hour"] else "✅ Normal",
                "🚨 Large Gap" if tz_info["timezone_gap_hours"] > 8 else "✅ Normal",
                "🚨 Cross-Continent" if tz_info["cross_continent_flag"] else "✅ Same Region",
                "🚨 Very Far" if location_distance > 5000 else ("⚠️ Far" if location_distance > 500 else "✅ Normal"),
                "🚨 High" if failed_attempts > 2 else "✅ Normal",
                "🚨 High" if transaction_velocity > 5 else "✅ Normal",
            ]
        }
        st.table(pd.DataFrame(summary_data))

# ==========================================================================
# TAB 2 — ABOUT & RESEARCH
# ==========================================================================
with tab_about:
    st.subheader("🔬 Why These 4 Models?")

    model_info = {
        "Model": ["Random Forest", "XGBoost", "Logistic Regression", "Neural Network (MLP)"],
        "Why Used": [
            "Handles imbalanced data well, robust to outliers. Standard baseline in fraud research.",
            "Top performer on tabular data. Used in winning Kaggle fraud solutions.",
            "Simple, interpretable. Useful for compliance & explainability to non-technical teams.",
            "Captures non-linear patterns, especially useful for timezone + location interactions."
        ],
        "Strength": [
            "Robust, low variance",
            "High accuracy",
            "Interpretable",
            "Non-linear patterns"
        ],
        "Weakness": [
            "Slower on large data",
            "Can overfit",
            "Assumes linearity",
            "Black-box, needs more data"
        ]
    }
    st.table(pd.DataFrame(model_info))

    st.subheader("🌍 Timezone Logic Explained")
    st.markdown("""
    **Example raised in presentation:**  
    - Transaction at **3 AM UTC**  
    - Customer is in **India** (UTC+5:30) → Local time = **8:30 AM** ✅ Normal  
    - Merchant is in **USA East** (UTC-5) → Local time = **10 PM** ✅ Normal  
    - But timezone gap = **10.5 hours** → **Cross-continent flag = 1** 🚨  
    
    Previously, the model only saw "hour = 3" and penalized it as a suspicious odd hour.
    Now, we correctly interpret that **3 AM UTC is a completely normal waking hour** 
    for both parties — but we still flag the **cross-continental geographic risk**.
    
    This is a critical distinction: **time of day ≠ suspicious** when you account for timezone.
    """)

    st.subheader("📚 Research Papers Referenced")
    papers = {
        "Paper": [
            "Dal Pozzolo et al. (2015)",
            "Bhattacharyya et al. (2011)",
            "Fiore et al. (2019)",
        ],
        "Title": [
            "Calibrating Probability with Undersampling for Unbalanced Classification",
            "Data mining for credit card fraud: A comparative study",
            "Using Generative Adversarial Networks for Improving Classification Effectiveness in Credit Card Fraud Detection",
        ],
        "Published In": [
            "IEEE SSCI",
            "Decision Support Systems (Elsevier)",
            "Information Sciences (Elsevier)",
        ],
        "Key Contribution": [
            "Validates time-based + amount-based features; RF as strong baseline",
            "Compares LR vs RF vs SVM — confirms ensemble superiority",
            "Validates neural networks for detecting non-linear fraud patterns",
        ]
    }
    st.table(pd.DataFrame(papers))
