from pathlib import Path

import pandas as pd
import pytest

from src.preprocessing import FEATURE_COLUMNS, build_features

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(ROOT / "data" / "raw_churn_data.csv")


def test_features_match_training_data(raw):
    stored = pd.concat([
        pd.read_parquet(ROOT / "data" / "X_train.parquet"),
        pd.read_parquet(ROOT / "data" / "X_test.parquet"),
    ]).sort_index()
    pd.testing.assert_frame_equal(build_features(raw), stored, check_dtype=False)


def test_single_row_keeps_all_columns(raw):
    assert list(build_features(raw.iloc[[0]]).columns) == FEATURE_COLUMNS


def test_unknown_country_is_rejected(raw):
    bad = raw.iloc[[0]].copy()
    bad["country"] = "Italy"
    with pytest.raises(ValueError):
        build_features(bad)