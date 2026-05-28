"""Audit the trained model: explainability (SHAP) and group fairness (Fairlearn).

Two distinct questions, answered together:

  * Explainability: which features does the model RELY ON, and what pushed any
    given prediction toward/away from default? (SHAP)
  * Fairness: does the model treat demographic GROUPS equitably -- i.e. are
    error rates similar across sex, age bands, foreign-worker status?
    (Fairlearn)

In a regulated domain like credit scoring you need to be able to answer both.
"""

from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fairlearn.metrics import (
    MetricFrame,
    count,
    demographic_parity_difference,
    equalized_odds_difference,
    selection_rate,
)
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
DUCKDB_PATH = REPO_ROOT / "data" / "loans.duckdb"
MODEL_PATH = REPO_ROOT / "models" / "loan_default_pipeline.joblib"
REPORTS_DIR = REPO_ROOT / "monitoring" / "audit"

TARGET, ID = "loan_default", "application_id"


def load_data():
    con = duckdb.connect(str(DUCKDB_PATH))
    df = con.execute("select * from features.fct_loan_features").df()
    con.close()
    df[["has_telephone", "is_foreign_worker"]] = df[["has_telephone", "is_foreign_worker"]].astype(int)
    y = df[TARGET]
    X = df.drop(columns=[TARGET, ID])
    return X, y


def shap_summary(pipeline, X_train, X_test):
    pre = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    Xt_train = pre.transform(X_train)
    Xt_test = pre.transform(X_test)

    explainer = shap.LinearExplainer(clf, Xt_train)
    shap_vals = explainer.shap_values(Xt_test)

    transformed_names = pre.get_feature_names_out()
    cat_cols = pre.transformers_[0][2]
    num_cols = pre.transformers_[1][2]

    def original(col):
        if col.startswith("num__"):
            return col[len("num__"):]
        if col.startswith("cat__"):
            body = col[len("cat__"):]
            for c in cat_cols:
                if body == c or body.startswith(c + "_"):
                    return c
        return col

    orig_lookup = {tn: original(tn) for tn in transformed_names}
    mean_abs = np.abs(shap_vals).mean(axis=0)
    importance = (
        pd.DataFrame({"transformed": transformed_names, "mean_abs_shap": mean_abs})
        .assign(feature=lambda d: d["transformed"].map(orig_lookup))
        .groupby("feature", as_index=False)["mean_abs_shap"].sum()
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return importance, shap_vals, Xt_test, transformed_names


def fairness_audit(y_true, y_pred, sensitive, name):
    metrics = {
        "recall": recall_score,
        "precision": precision_score,
        "f1": f1_score,
        "selection_rate": selection_rate,
        "n": count,
    }
    mf = MetricFrame(metrics=metrics, y_true=y_true, y_pred=y_pred, sensitive_features=sensitive)
    dpd = demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive)
    eod = equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)
    print(f"\n--- Fairness by {name} ---")
    print(mf.by_group.round(3).to_string())
    print(f"  demographic_parity_difference = {dpd:.3f}")
    print(f"  equalized_odds_difference     = {eod:.3f}")
    return mf.by_group, dpd, eod


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = joblib.load(MODEL_PATH)
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    y_pred = pipeline.predict(X_test)

    print("=" * 60)
    print("EXPLAINABILITY (SHAP) -- what the model relies on")
    print("=" * 60)
    importance, shap_vals, Xt_test, tnames = shap_summary(pipeline, X_train, X_test)
    print("\nTop 10 features by mean |SHAP|:")
    print(importance.head(10).to_string(index=False))
    importance.to_csv(REPORTS_DIR / "shap_feature_importance.csv", index=False)

    plt.figure()
    shap.summary_plot(shap_vals, Xt_test, feature_names=tnames, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_summary.png", dpi=120, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("FAIRNESS (Fairlearn) -- does the model treat groups equitably?")
    print("=" * 60)
    rows = []
    for attr in ["sex", "age_band", "is_foreign_worker"]:
        by_group, dpd, eod = fairness_audit(y_test, y_pred, X_test[attr], attr)
        by_group.to_csv(REPORTS_DIR / f"fairness_by_{attr}.csv")
        rows.append({"attribute": attr, "demographic_parity_diff": dpd, "equalized_odds_diff": eod})
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "fairness_disparities.csv", index=False)

    print(f"\nArtifacts saved under {REPORTS_DIR.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()