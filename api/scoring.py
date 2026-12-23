import json
from pathlib import Path

import joblib
import pandas as pd
import shap

from src.preprocessing import build_features

ROOT = Path(__file__).parent.parent
MODEL_DIR = ROOT / "artifacts" / "models"


def native(v):
    """Turn a NumPy scalar into a plain Python value so it can be sent as JSON."""
    return v.item() if hasattr(v, "item") else v


class Scorer:
    def __init__(self):
        with open(MODEL_DIR / "model_config.json") as f:
            self.cfg = json.load(f)
        self.model = joblib.load(MODEL_DIR / "churn_model.joblib")
        self.seg = joblib.load(MODEL_DIR / "segmentation.joblib")
        self.explainer = shap.TreeExplainer(self.model)

    def score(self, raw: pd.DataFrame) -> list[dict]:
        raw = raw.copy()
        # Training stored these two flags as 0/1 integers, so match that exactly.
        raw["credit_card"] = raw["credit_card"].astype(int)
        raw["active_member"] = raw["active_member"].astype(int)

        names = self.cfg["feature_names"]
        X = build_features(raw)[names]

        scores = self.model.predict_proba(X)[:, 1]
        Z = self.seg["scaler"].transform(X[self.seg["features"]])
        segment_ids = self.seg["kmeans"].predict(Z)

        sv = self.explainer(X)
        contrib = sv.values[:, :, 1]
        base = sv.base_values[:, 1]
        records = X.to_dict("records")

        results = []
        for i, rec in enumerate(records):
            items = [
                {"feature": f, "value": native(rec[f]),
                 "contribution": round(float(contrib[i, j]), 4)}
                for j, f in enumerate(names)
            ]
            items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
            results.append({
                "churn_score": float(scores[i]),
                "flagged": bool(scores[i] >= self.cfg["threshold"]),
                "threshold": self.cfg["threshold"],
                "segment": self.seg["segment_names"][int(segment_ids[i])],
                "explanation": {"base_value": round(float(base[i]), 4),
                                "contributions": items},
            })
        return results