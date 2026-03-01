# feature_engineering.py
"""
Feature engineering for Credit Card Fraud Detection.

Reference:
  Dal Pozzolo et al. (2015) - "Calibrating Probability with Undersampling for 
  Unbalanced Classification" - IEEE SSCI. This paper highlights the importance 
  of time-based and amount-based features in fraud detection.

  Bhattacharyya et al. (2011) - "Data mining for credit card fraud: A comparative 
  study" - Decision Support Systems. Validates use of velocity, location distance,
  and behavioral deviation features.
"""

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Timezone offset mapping (hours from UTC)
# Used to determine if the transaction time makes sense for the customer's 
# home country vs. the merchant's country.
# ---------------------------------------------------------------------------
TIMEZONE_OFFSETS = {
    "India":         +5.5,
    "USA_East":      -5.0,   # EST
    "USA_West":      -8.0,   # PST
    "UK":             0.0,
    "Germany":       +1.0,
    "Japan":         +9.0,
    "Australia":    +10.0,
    "UAE":           +4.0,
    "Singapore":     +8.0,
}

def get_local_hour(utc_hour: float, timezone_offset: float) -> float:
    """Convert UTC hour to local hour for a given timezone offset."""
    return (utc_hour + timezone_offset) % 24

def is_odd_hour(local_hour: float) -> int:
    """
    Returns 1 if the transaction happens between midnight and 5 AM local time.
    Fraudulent transactions are disproportionately made during odd hours.
    (Reference: Dal Pozzolo et al., 2015)
    """
    return int(0 <= local_hour < 5)

def compute_timezone_mismatch(
    transaction_hour_utc: float,
    customer_country: str,
    merchant_country: str
) -> dict:
    """
    Key insight from presentation feedback:
    A transaction at 3 AM in India (UTC+5:30) is actually ~9:30 PM prior day in USA (UTC-5).
    So the RAW hour alone is misleading — we need to check:
      1. What time is it locally for the customer? (Is it suspicious hour for them?)
      2. What time is it locally for the merchant? (Is it normal business hour?)
      3. Is there a large timezone gap suggesting cross-continental transaction?

    Returns a dict with:
      - customer_local_hour: local time where customer is
      - merchant_local_hour: local time where merchant is
      - customer_odd_hour: 1 if customer is transacting at unusual hour
      - merchant_odd_hour: 1 if merchant location is at unusual hour
      - timezone_gap: absolute hour difference between customer & merchant timezones
      - cross_continent_flag: 1 if timezone gap > 8 hours (e.g., India-USA is 10.5 hrs)
    """
    cust_offset = TIMEZONE_OFFSETS.get(customer_country, 0.0)
    merch_offset = TIMEZONE_OFFSETS.get(merchant_country, 0.0)

    cust_local  = get_local_hour(transaction_hour_utc, cust_offset)
    merch_local = get_local_hour(transaction_hour_utc, merch_offset)
    tz_gap      = abs(cust_offset - merch_offset)

    return {
        "customer_local_hour":   cust_local,
        "merchant_local_hour":   merch_local,
        "customer_odd_hour":     is_odd_hour(cust_local),
        "merchant_odd_hour":     is_odd_hour(merch_local),
        "timezone_gap_hours":    tz_gap,
        "cross_continent_flag":  int(tz_gap > 8),   # India->USA is ~10.5 hrs gap
    }

def engineer_features(input_dict: dict, customer_country: str = "India",
                       merchant_country: str = "India") -> pd.DataFrame:
    """
    Full feature engineering pipeline.
    
    Parameters
    ----------
    input_dict        : raw transaction fields from UI
    customer_country  : where the cardholder is registered (default India)
    merchant_country  : where the merchant is located

    Returns
    -------
    pd.DataFrame with all engineered features ready for scaling + prediction.
    """
    df = pd.DataFrame([input_dict])

    # ---- 1. Amount-based features ----------------------------------------
    # Spending deviation from personal average (behavioral anomaly signal)
    df["amount_increase_percent"] = (
        (df["amount"] - df["avg_spend"]) / (df["avg_spend"] + 1)
    ) * 100
    df["amount_to_avg_ratio"] = df["amount"] / (df["avg_spend"] + 1)

    # ---- 2. Time & Timezone features -------------------------------------
    tz_info = compute_timezone_mismatch(
        transaction_hour_utc = float(df["transaction_time"].iloc[0]),
        customer_country     = customer_country,
        merchant_country     = merchant_country
    )
    df["customer_local_hour"]  = tz_info["customer_local_hour"]
    df["merchant_local_hour"]  = tz_info["merchant_local_hour"]
    df["customer_odd_hour"]    = tz_info["customer_odd_hour"]
    df["merchant_odd_hour"]    = tz_info["merchant_odd_hour"]
    df["timezone_gap_hours"]   = tz_info["timezone_gap_hours"]
    df["cross_continent_flag"] = tz_info["cross_continent_flag"]

    # Normalized UTC hour (0-1) — kept for backward compatibility
    df["transaction_time_norm"] = df["transaction_time"] / 24.0

    # ---- 3. Location features --------------------------------------------
    df["high_distance"]        = (df["location_distance"] > 500).astype(int)
    df["very_high_distance"]   = (df["location_distance"] > 5000).astype(int)

    # Cross-continent + high distance = very strong fraud signal
    df["geo_risk_flag"] = (
        (df["cross_continent_flag"] == 1) & (df["location_distance"] > 5000)
    ).astype(int)

    # ---- 4. Behavioral risk features ------------------------------------
    df["high_failed_attempts"] = (df["failed_attempts"] > 2).astype(int)
    df["high_velocity"]        = (df["transaction_velocity"] > 5).astype(int)

    # Combined risk score (heuristic — helps tree-based models)
    df["composite_risk"] = (
        df["high_distance"] +
        df["high_failed_attempts"] +
        df["high_velocity"] +
        df["customer_odd_hour"] +
        df["cross_continent_flag"]
    )

    # ---- Final feature set (must match training columns) -----------------
    feature_cols = [
        "amount", "avg_spend", "transaction_time_norm",
        "location_distance", "failed_attempts", "transaction_velocity",
        "amount_increase_percent", "amount_to_avg_ratio",
        "customer_local_hour", "merchant_local_hour",
        "customer_odd_hour", "merchant_odd_hour",
        "timezone_gap_hours", "cross_continent_flag",
        "high_distance", "very_high_distance", "geo_risk_flag",
        "high_failed_attempts", "high_velocity", "composite_risk"
    ]

    return df[feature_cols]
