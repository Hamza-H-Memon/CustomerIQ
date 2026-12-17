import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "artifacts" / "models"

THRESHOLD = 0.45
FN_COST = 600
FP_COST = 45

X_train = pd.read_parquet(DATA_DIR / "X_train.parquet")
X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")
y_train = pd.read_parquet(DATA_DIR / "y_train.parquet")["churn"]
y_test = pd.read_parquet(DATA_DIR / "y_test.parquet")["churn"]

model = RandomForestClassifier(random_state=42, class_weight="balanced")
model.fit(X_train, y_train)

probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= THRESHOLD).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

print(f"Missed churners (fn): {fn}")
print(f"False alarms (fp): {fp}")
print(f"Total cost: £{fn * FN_COST + fp * FP_COST:,}")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_DIR / "churn_model.joblib")

config = {
    "threshold": THRESHOLD,
    "fn_cost": FN_COST,
    "fp_cost": FP_COST,
    "feature_names": X_train.columns.tolist(),
}
with open(MODEL_DIR / "model_config.json", "w") as f:
    json.dump(config, f, indent=2)

print(f"Saved model and config to {MODEL_DIR}")