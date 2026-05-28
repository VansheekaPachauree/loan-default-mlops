from pathlib import Path
import duckdb
import pandas as pd

RAW_COLUMNS = [
    "checking_status", "duration_months", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment_since", "installment_rate", "personal_status_sex",
    "other_debtors", "residence_since", "property_type", "age_years",
    "other_installment_plans", "housing", "existing_credits", "job", "num_dependents",
    "telephone", "foreign_worker", "credit_risk",
]
DEFAULT_SOURCE = Path(__file__).resolve().parents[3] / "data" / "raw_source" / "german.data"

def load_raw(db_path, source_path=DEFAULT_SOURCE):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(source_path, sep=r"\s+", header=None, names=RAW_COLUMNS)
    df.insert(0, "application_id", range(1, len(df) + 1))
    con = duckdb.connect(str(db_path))
    con.execute("CREATE SCHEMA IF NOT EXISTS raw;")
    con.register("df_raw", df)
    con.execute("CREATE OR REPLACE TABLE raw.loan_applications AS SELECT * FROM df_raw;")
    rows = con.execute("SELECT COUNT(*) FROM raw.loan_applications;").fetchone()[0]
    con.close()
    return rows


if __name__ == "__main__":
    n = load_raw("data/loans.duckdb")
    print(f"Loaded {n} rows into raw.loan_applications")