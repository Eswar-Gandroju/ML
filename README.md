# 💳 Credit Card Fraud Detection System

## 📁 Folder Structure

```
fraud_detection/
│
├── app.py                   ← Streamlit UI (main dashboard)
├── feature_engineering.py   ← Feature creation + timezone logic
├── model_pipeline.py        ← Model training definitions (4 models)
├── predictor.py             ← Loads models & runs predictions
├── train_models.py          ← Run this ONCE to train & save models
├── requirements.txt         ← All Python packages needed
│
├── data/
│   └── creditcard_2023.csv  ← Your dataset (put it here)
│
└── model_store/             ← Auto-created when you train
    ├── scaler.pkl
    ├── rf_model.pkl
    ├── xgb_model.pkl
    ├── lr_model.pkl
    ├── mlp_model.pkl
    └── feature_columns.pkl
```

---

## ✅ Step-by-Step Execution

### Step 1 — Install Python
Make sure you have **Python 3.9 or above**.
Check by running:
```
python --version
```

---

### Step 2 — Create a Virtual Environment (Recommended)
A virtual environment keeps your project packages isolated.

**On Windows:**
```
python -m venv venv
venv\Scripts\activate
```

**On Mac/Linux:**
```
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` appear at the start of your terminal line.

---

### Step 3 — Install Requirements
```
pip install -r requirements.txt
```
This installs: streamlit, pandas, numpy, scikit-learn, xgboost, plotly, joblib.

---

### Step 4 — Place Your Dataset
Put your `creditcard_2023.csv` inside the `data/` folder:
```
fraud_detection/
└── data/
    └── creditcard_2023.csv   ← here
```

---

### Step 5 — Train the Models (Run ONCE)
This creates all `.pkl` files inside `model_store/`:
```
python train_models.py
```

You should see output like:
```
RF  AUC: 0.9993
XGB AUC: 0.9972
LR  AUC: 0.9535
MLP AUC: 0.9639
All models saved!
```

**You only need to run this once.** After that, the models are saved and reused.

---

### Step 6 — Launch the Dashboard
```
streamlit run app.py
```

Your browser will automatically open at:
```
http://localhost:8501
```

---

## ⚠️ Common Errors & Fixes

| Error | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'streamlit'` | Run `pip install -r requirements.txt` again |
| `FileNotFoundError: model_store/rf_model.pkl` | You forgot Step 5 — run `python train_models.py` first |
| `FileNotFoundError: data/creditcard_2023.csv` | Place your CSV inside the `data/` folder |
| `streamlit: command not found` | Try `python -m streamlit run app.py` instead |
| `No module named 'xgboost'` | Run `pip install xgboost` separately |

---

## 🔁 Every Time You Work on This Project

```bash
# 1. Activate virtual environment
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux

# 2. Run the app
streamlit run app.py
```

You do NOT need to retrain models every time — only if you change the dataset or features.