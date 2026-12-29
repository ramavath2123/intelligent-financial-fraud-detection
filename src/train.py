import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import train_test_split

from src.features import load_dataset, fit_scaler, transform_features
from src.models import train_autoencoder, reconstruction_errors

def evaluate(name, y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "model": name,
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
        "classification_report": classification_report(
            y_true, predictions, output_dict=True, zero_division=0
        )
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/creditcard.csv")
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(args.data)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    scaler = fit_scaler(X_train_raw)
    X_train = transform_features(X_train_raw, scaler)
    X_test = transform_features(X_test_raw, scaler)

    # Class weighting helps the supervised baseline learn from rare fraud cases.
    rf = RandomForestClassifier(
        n_estimators=250, class_weight="balanced_subsample",
        min_samples_leaf=2, n_jobs=-1, random_state=42
    )
    rf.fit(X_train, y_train)
    models = {"random_forest": rf}
    metrics = {"random_forest": evaluate("random_forest", y_test, rf.predict_proba(X_test)[:, 1])}

    try:
        from xgboost import XGBClassifier
        negatives = int((y_train == 0).sum())
        positives = max(int((y_train == 1).sum()), 1)
        xgb = XGBClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85,
            scale_pos_weight=negatives / positives,
            eval_metric="aucpr", tree_method="hist",
            random_state=42, n_jobs=-1
        )
        xgb.fit(X_train, y_train, verbose=False)
        models["xgboost"] = xgb
        metrics["xgboost"] = evaluate("xgboost", y_test, xgb.predict_proba(X_test)[:, 1])
    except ImportError:
        print("XGBoost is not installed; continuing with Random Forest.")

    # Train the autoencoder only on legitimate training examples.
    legitimate = X_train[y_train.to_numpy() == 0]
    autoencoder = train_autoencoder(legitimate.to_numpy(), epochs=args.epochs)
    train_errors = reconstruction_errors(autoencoder, legitimate.to_numpy())
    test_errors = reconstruction_errors(autoencoder, X_test.to_numpy())
    # Threshold is learned from legitimate training reconstruction errors only.
    ae_threshold = float(np.quantile(train_errors, 0.995))
    # Convert anomaly error to a bounded score for ranking/inspection.
    ae_prob = 1.0 / (1.0 + np.exp(-np.clip(
        (test_errors - ae_threshold) / (np.std(train_errors) + 1e-8), -30, 30
    )))
    metrics["autoencoder"] = evaluate("autoencoder", y_test, ae_prob, threshold=0.5)

    bundle = {
        "scaler": scaler,
        "models": models,
        "feature_columns": list(X.columns),
        "ae_threshold": ae_threshold,
        "ae_error_std": float(np.std(train_errors) + 1e-8)
    }
    joblib.dump(bundle, output / "supervised.joblib")
    import torch
    torch.save(autoencoder.state_dict(), output / "autoencoder.pt")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: {m: v for m, v in val.items() if m != "classification_report"}
                      for k, val in metrics.items()}, indent=2))
    print(f"Saved model artifacts to: {output.resolve()}")

if __name__ == "__main__":
    main()
