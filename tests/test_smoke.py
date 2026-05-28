"""Smoke tests run in CI after the pipeline builds.

Validates two things that must always hold:
  1. The feature table exists, is non-empty, has a clean binary target, unique IDs.
  2. A model can be trained on it and returns valid probabilities.
"""

from pathlib import Path

import duckdb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
DUCKDB_PATH = REPO_ROOT / "data" / "loans.duckdb"


def _load():
    con = duckdb.connect(str(DUCKDB_PATH))
    df = con.execute("select * from features.fct_loan_features").df()
    con.close()
    return df


def test_feature_table_is_valid():
    df = _load()
    assert len(df) > 0
    assert set(df["loan_default"].unique()) <= {0, 1}
    assert df["application_id"].is_unique


def test_model_trains_and_predicts():
    df = _load()
    df[["has_telephone", "is_foreign_worker"]] = df[["has_telephone", "is_foreign_worker"]].astype(int)
    y = df["loan_default"]
    X = df.drop(columns=["loan_default", "application_id"])
    cat = X.select_dtypes(include="object").columns.tolist()
    num = X.select_dtypes(exclude="object").columns.tolist()
    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
            ("num", StandardScaler(), num),
        ])),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit(X, y)
    proba = pipe.predict_proba(X.head(5))[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()