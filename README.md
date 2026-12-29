# Intelligent Financial Fraud Detection System

An end-to-end machine-learning starter project for credit-card transaction fraud detection.
It combines supervised models (Random Forest and XGBoost), an unsupervised PyTorch
autoencoder, SHAP explanations, a FastAPI inference service, and a Streamlit dashboard.

> **Important:** This is a portfolio/educational project, not a production banking control.
> The included Kaggle dataset is anonymized and historical. Do not use this system to make
> real financial decisions without independent validation, security review, monitoring,
> and compliance approval.

## 1. Features

- Handles the highly imbalanced Kaggle credit-card fraud dataset.
- Stratified train/test split.
- Random Forest and XGBoost supervised classifiers.
- Autoencoder trained on legitimate transactions to flag unusual patterns.
- Precision, recall, F1, ROC-AUC and PR-AUC evaluation.
- SHAP explanations for the XGBoost model (optional dependency at runtime).
- Risk score from 0–100 and configurable alert threshold.
- FastAPI prediction endpoint and Streamlit demo dashboard.

## 2. Dataset

Download `creditcard.csv` from:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place it here:

```text
data/creditcard.csv
```

The expected columns are `Time`, `V1` ... `V28`, `Amount`, and `Class` (`1` = fraud).

Do not commit the dataset to GitHub unless you have checked the dataset's terms and size.
The `.gitignore` excludes it by default.

## 3. Setup

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 4. Train models

```bash
python -m src.train --data data/creditcard.csv --output artifacts
```

Training creates:
- `artifacts/supervised.joblib` — preprocessing, Random Forest, XGBoost (if installed)
- `artifacts/autoencoder.pt` — PyTorch autoencoder
- `artifacts/metrics.json` — held-out test metrics and selected threshold

The script uses a stratified split and reports metrics on the untouched test set.
It does not use accuracy as the primary metric because the dataset is highly imbalanced.

## 5. Start the API

```bash
uvicorn app.api:app --reload
```

Open http://127.0.0.1:8000/docs for interactive API documentation.

### Predict endpoint

`POST /predict`

Send a JSON object containing all feature values. Example:

```json
{
  "Time": 10000,
  "V1": -1.3, "V2": 0.7, "V3": 1.2, "V4": -0.4,
  "V5": 0.2, "V6": -0.1, "V7": 0.3, "V8": 0.1,
  "V9": -0.2, "V10": 0.4, "V11": -0.5, "V12": 0.6,
  "V13": -0.2, "V14": 0.1, "V15": 0.3, "V16": -0.1,
  "V17": 0.2, "V18": 0.1, "V19": -0.2, "V20": 0.1,
  "V21": 0.0, "V22": 0.2, "V23": -0.1, "V24": 0.1,
  "V25": -0.2, "V26": 0.1, "V27": 0.0, "V28": 0.1,
  "Amount": 149.62
}
```

This is only a request-shape example, not a known fraudulent or legitimate transaction.

## 6. Run the dashboard

In a second terminal:

```bash
streamlit run dashboard.py
```

The API must be running at `http://127.0.0.1:8000`.

## 7. Repository structure

```text
intelligent-financial-fraud-detection/
├── app/
│   └── api.py
├── data/
│   └── .gitkeep
├── artifacts/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── features.py
│   ├── models.py
│   ├── train.py
│   └── inference.py
├── dashboard.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 8. Next improvements

- Add time-aware validation and out-of-time testing.
- Calibrate probabilities and tune thresholds using business costs.
- Add drift monitoring and model versioning.
- Add authentication, rate limiting, audit logs and automated tests.
- Compare against cost-sensitive learning and additional anomaly detectors.
- Add a model card documenting limitations and dataset bias.

## Metrics interpretation

- **Recall:** fraction of actual fraud cases detected.
- **Precision:** fraction of flagged transactions that are actually fraud.
- **PR-AUC:** especially informative when fraud is rare.
- **False-positive rate:** legitimate transactions incorrectly flagged.

Always inspect the confusion matrix and select an operating threshold based on the trade-off
between missed fraud and false alarms.
