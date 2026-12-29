from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch

from src.models import FraudAutoencoder
from src.features import transform_features

class FraudPredictor:
    def __init__(self, artifact_dir="artifacts"):
        artifact_dir = Path(artifact_dir)
        bundle_path = artifact_dir / "supervised.joblib"
        ae_path = artifact_dir / "autoencoder.pt"
        if not bundle_path.exists() or not ae_path.exists():
            raise FileNotFoundError(
                "Trained artifacts not found. Run: python -m src.train --data data/creditcard.csv"
            )
        self.bundle = joblib.load(bundle_path)
        self.feature_columns = self.bundle["feature_columns"]
        self.ae = FraudAutoencoder(len(self.feature_columns))
        self.ae.load_state_dict(torch.load(ae_path, map_location="cpu"))
        self.ae.eval()

    def predict(self, transaction: dict):
        missing = set(self.feature_columns) - set(transaction)
        if missing:
            raise ValueError(f"Missing features: {sorted(missing)}")
        raw = pd.DataFrame([{c: transaction[c] for c in self.feature_columns}])
        scaled = transform_features(raw, self.bundle["scaler"])
        model_scores = {}
        for name, model in self.bundle["models"].items():
            model_scores[name] = float(model.predict_proba(scaled)[:, 1][0])

        with torch.no_grad():
            x = torch.tensor(scaled.to_numpy(), dtype=torch.float32)
            reconstructed = self.ae(x)
            error = float(torch.mean((x - reconstructed) ** 2).item())
        threshold = self.bundle["ae_threshold"]
        error_std = self.bundle["ae_error_std"]
        ae_score = float(1.0 / (1.0 + np.exp(-np.clip(
            (error - threshold) / error_std, -30, 30
        ))))
        model_scores["autoencoder_anomaly_score"] = ae_score

        supervised = model_scores.get("xgboost", model_scores["random_forest"])
        # Transparent baseline blend; tune using validation data and operational costs.
        risk_score = int(round(100 * (0.8 * supervised + 0.2 * ae_score)))
        return {
            "risk_score": max(0, min(100, risk_score)),
            "risk_level": "high" if risk_score >= 70 else "medium" if risk_score >= 35 else "low",
            "model_scores": model_scores,
            "autoencoder_reconstruction_error": error,
            "note": "Educational model output; not a confirmed fraud determination."
        }
