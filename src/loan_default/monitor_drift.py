"""Monitor data drift between training reference and a current sample.

Builds a small data-drift report comparing a 'reference' dataset (a slice of the
training features) to a 'current' dataset. To prove the detector actually works,
we run TWO comparisons:

  1. Reference vs an unshifted current sample   -> expect: little drift
  2. Reference vs a deliberately shifted sample -> expect: clear drift flagged

Each produces an HTML report under monitoring/reports/ that you can open in a
browser to see drift per feature, with statistical tests applied automatically.
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

REPO_ROOT = Path(__file__).resolve().parents[2]
DUCKDB_PATH = REPO_ROOT / "data" / "loans.duckdb"
REPORTS_DIR = REPO_ROOT / "monitoring" / "reports"


def load_features() -> pd.DataFrame:
    """Load the feature table; drop the ID and target -- drift checks inputs only."""
    con = duckdb.connect(str(DUCKDB_PATH))
    df = con.execute("select * from features.fct_loan_features").df()
    con.close()
    return df.drop(columns=["application_id", "loan_default"])


def shift(df: pd.DataFrame) -> pd.DataFrame:
    """Deliberately drift several features to mimic a changed applicant population.

    Mirrors realistic shifts a credit team might see: younger applicants, larger
    loan amounts, more applicants with overdrawn checking accounts.
    """
    rng = np.random.RandomState(42)
    out = df.copy()
    out["age_years"] = (out["age_years"] - 10).clip(lower=18)
    out["age_band"] = pd.cut(
        out["age_years"], bins=[0, 25, 35, 45, 60, 120],
        labels=["under_25", "25_34", "35_44", "45_59", "60_plus"],
    ).astype(str)
    out["credit_amount"] = (out["credit_amount"] * 1.5).astype(int)
    out["credit_per_month"] = (out["credit_amount"] / out["duration_months"]).round(2)
    mask = rng.rand(len(out)) < 0.4
    out.loc[mask, "checking_status"] = "lt_0_dm"
    return out


def run_report(reference: pd.DataFrame, current: pd.DataFrame, name: str):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=reference, current_data=current)
    out_path = REPORTS_DIR / f"{name}.html"
    snapshot.save_html(str(out_path))
    summary = snapshot.dict()["metrics"][0]["value"]
    return out_path, summary


def main():
    df = load_features()
    rng = np.random.RandomState(42)
    is_ref = rng.rand(len(df)) < 0.7
    reference = df[is_ref].reset_index(drop=True)
    current_clean = df[~is_ref].reset_index(drop=True)
    current_shifted = shift(current_clean)

    print(f"Reference: {len(reference)} rows | Current: {len(current_clean)} rows\n")

    for name, current in [("no_shift", current_clean), ("shifted", current_shifted)]:
        path, summary = run_report(reference, current, f"drift_{name}")
        n_drifted = int(summary["count"])
        share = summary["share"]
        verdict = "DRIFT DETECTED" if share >= 0.20 else "OK (within noise)"
        print(f"[{name:9s}] {n_drifted:>2d} / 23 features drifted "
              f"({share:.1%})  ->  {verdict}")
        print(f"            report: {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()