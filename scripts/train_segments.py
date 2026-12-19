from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "artifacts" / "models"

CLUSTER_FEATURES = ["age", "balance", "products_number",
                    "active_member", "country_Germany", "country_Spain"]

SEGMENT_NAMES = {
    0: "France, no balance",
    1: "France, funded",
    2: "Germany",
    3: "Spain",
    4: "Seniors",
}

X_train = pd.read_parquet(DATA_DIR / "X_train.parquet")
y_train = pd.read_parquet(DATA_DIR / "y_train.parquet")["churn"]

scaler = StandardScaler()
Z_train = scaler.fit_transform(X_train[CLUSTER_FEATURES])

kmeans = KMeans(n_clusters=5, n_init=10, random_state=42)
labels = kmeans.fit_predict(Z_train)

# Cluster numbers are arbitrary, so check that each id still matches its name.
profile = X_train.assign(segment=labels).groupby("segment").mean()
EXPECTED = {
    "France, no balance": lambda p: p["has_zero_balance"] > 0.8 and p["country_Germany"] < 0.01 and p["country_Spain"] < 0.01,
    "France, funded": lambda p: p["balance"] > 100000 and p["country_Germany"] < 0.01 and p["country_Spain"] < 0.01,
    "Germany": lambda p: p["country_Germany"] > 0.99,
    "Spain": lambda p: p["country_Spain"] > 0.99,
    "Seniors": lambda p: p["age"] > 55,
}
for seg_id, name in SEGMENT_NAMES.items():
    assert EXPECTED[name](profile.loc[seg_id]), f"Segment {seg_id} does not look like '{name}'"

summary = pd.DataFrame({"name": pd.Series(labels).map(SEGMENT_NAMES), "churn": y_train.values})
print(summary.groupby("name")["churn"].agg(customers="size", churn_rate="mean").round(3))

MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(
    {"scaler": scaler, "kmeans": kmeans,
     "features": CLUSTER_FEATURES, "segment_names": SEGMENT_NAMES},
    MODEL_DIR / "segmentation.joblib",
)
print(f"Saved segmentation to {MODEL_DIR}")