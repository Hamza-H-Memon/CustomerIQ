import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import run_pipeline, save_processed_data

df = pd.read_csv(ROOT / "data" / "raw_churn_data.csv")
X_train, X_test, y_train, y_test = run_pipeline(df)

print("X_train:", X_train.shape, "X_test:", X_test.shape)
print("churn rate train / test:", round(y_train.mean(), 4), round(y_test.mean(), 4))

save_processed_data(X_train, X_test, y_train, y_test, output_dir=ROOT / "data")