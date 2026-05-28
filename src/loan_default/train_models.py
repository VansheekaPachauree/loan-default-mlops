"""Train baseline credit-default models and log them to MLflow.

Reads the dbt feature table (features.fct_loan_features), trains each model inside a
preprocessing pipeline, evaluates on metrics chosen for THIS problem (recall and
ROC-AUC headline; F1 as a stability check; F2 to honour the 5:1 cost asymmetry;
precision/accuracy for completeness), and logs everything to MLflow.
"""

from pathlib import Path

import joblib                                          # <-- NEW: for saving the model
import duckdb
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, fbeta_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
DUCKDB_PATH = REPO_ROOT / "data" / "loans.duckdb"
MLRUNS_PATH = REPO_ROOT / "mlruns"
TARGET, ID_COL = "loan_default", "application_id"


def load_features():
    con = duckdb.connect(str(DUCKDB_PATH))
    df = con.execute("select * from features.fct_loan_features").df()
    con.close()
    return df


def build_pipeline(classifier, cat_cols, num_cols):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])
    return Pipeline([("prep", pre), ("clf", classifier)])


def evaluate(y_true, y_pred, y_proba):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "f2": fbeta_score(y_true, y_pred, beta=2),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def train_and_log(name, classifier, splits, cat_cols, num_cols):
    X_train, X_test, y_train, y_test = splits
    with mlflow.start_run(run_name=name):
        pipe = build_pipeline(classifier, cat_cols, num_cols)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate(y_test, y_pred, y_proba)
        mlflow.log_param("model", name)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipe, name="model")
    print(f"=== {name} ===")
    for k, v in metrics.items():
        print(f"  {k:10s}: {v:.3f}")
    return metrics


def main():
    mlflow.set_tracking_uri(MLRUNS_PATH.as_uri())
    mlflow.set_experiment("loan_default")

    df = load_features()
    df[["has_telephone", "is_foreign_worker"]] = df[["has_telephone", "is_foreign_worker"]].astype(int)
    y = df[TARGET]
    X = df.drop(columns=[TARGET, ID_COL])
    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = X.select_dtypes(exclude="object").columns.tolist()

    splits = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    train_and_log(
        "logistic_regression",
        LogisticRegression(max_iter=1000, class_weight="balanced"),
        splits, cat_cols, num_cols,
    )

    train_and_log(
        "random_forest",
        RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
        splits, cat_cols, num_cols,
    )

    # === NEW: save the chosen model for serving ===
    # Logistic regression won on cost-appropriate metrics. Refit on ALL data
    # (no held-out split needed once a model is chosen) and dump to disk.
    production_pipe = build_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced"),
        cat_cols, num_cols,
    )
    production_pipe.fit(X, y)
    model_path = REPO_ROOT / "models" / "loan_default_pipeline.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(production_pipe, model_path)
    print(f"Saved production model to {model_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
