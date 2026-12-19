# Credit Ledger — Credit Risk Assessment

A FastAPI web application for assessing consumer loan default risk using a calibrated XGBoost pipeline, complete with a clean static underwriting UI and REST API.

- **Live Demo:** https://credit-ledger-ydmg.onrender.com/
- **API Docs (Swagger):** https://credit-ledger-ydmg.onrender.com/docs

> **Note:** The app is hosted on Render's free tier, so the first request after a period of inactivity may take ~30–60 seconds to wake up.

## Overview

- **Backend:** FastAPI + Uvicorn + Pydantic (`main.py`)
- **Frontend:** Static HTML/CSS/JS underwriting desk (`static/`)
- **Model:** `CalibratedClassifierCV` wrapping a scikit-learn preprocessing pipeline and XGBoost classifier (`credit_risk_model.pkl`) with a tuned classification threshold (`best_threshold.pkl`)
- **Training & Analysis:** `Credit_Risk.ipynb` (includes model comparison, calibration, and SHAP explainability) using `credit_risk_dataset.csv`

## Project Structure

```text
.
├── main.py                  # FastAPI server, model loading, and /predict endpoint
├── static/                  # Frontend UI (index.html, script.js, style.css)
├── credit_risk_model.pkl    # Trained calibrated XGBoost pipeline
├── best_threshold.pkl       # Decision threshold for High Risk vs Low Risk
├── Credit_Risk.ipynb        # Data exploration, training, calibration, and SHAP notebook
├── credit_risk_dataset.csv  # Dataset used in the notebook
├── requirements.txt         # Pinned Python dependencies
├── render.yaml              # Render deployment blueprint
├── .python-version          # Python 3.12.13 for Render
└── runtime.txt              # Python 3.12.13 runtime specification
```

## Run Locally

Requires **Python 3.12+** (`xgboost==3.4.1` requires `Python>=3.12`).

```powershell
# Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Start the server
uvicorn main:app --reload
```

Open http://127.0.0.1:8000 for the web UI or http://127.0.0.1:8000/docs for interactive API docs.

*(On Windows, `main.py` automatically falls back to substituting a native XGBoost `rng_state` in memory if the Linux-pickled model triggers `XGBoostError: input stream corrupted`. On Linux/Render, the model loads directly without fallback.)*

## API Usage

### `POST /predict`

**Request body:**

```json
{
  "person_age": 30,
  "person_income": 60000.0,
  "person_home_ownership": "RENT",
  "person_emp_length": 5.0,
  "loan_intent": "PERSONAL",
  "loan_grade": "B",
  "loan_amnt": 10000.0,
  "loan_int_rate": 11.0,
  "loan_percent_income": 0.17,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 5
}
```

**Response:**

```json
{
  "default_probability": 0.01856014871696785,
  "default_prediction": 0,
  "threshold": 0.6951976431239382,
  "Result": "Low Risk"
}
```

**PowerShell example:**

```powershell
Invoke-RestMethod -Uri "https://credit-ledger-ydmg.onrender.com/predict" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"person_age":30,"person_income":60000,"person_home_ownership":"RENT","person_emp_length":5,"loan_intent":"PERSONAL","loan_grade":"B","loan_amnt":10000,"loan_int_rate":11,"loan_percent_income":0.17,"cb_person_default_on_file":"N","cb_person_cred_hist_length":5}'
```

## Deployment

Configured for [Render](https://render.com/) via `render.yaml` (`PYTHON_VERSION: 3.12.13`) and `.python-version`. Pushes to `main` trigger automatic redeploys (`autoDeploy: true`).
