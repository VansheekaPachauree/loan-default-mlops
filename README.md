# Loan Default — End-to-End MLOps Pipeline

A production-style machine learning system for credit default prediction,
built end to end on free, local tooling. The intent of this project is not the
model itself — credit default is a deliberately well-understood problem — but
the engineering lifecycle around the model: versioned and tested data
transformations, experiment tracking, a containerised prediction service,
drift monitoring, explainability and fairness auditing, and continuous
integration. The point is to demonstrate not just "I can train a model," but
"I can deliver and maintain one as a system."
## Architecture

```mermaid
flowchart LR
    A[german.data<br/>1,000 real applications] --> B[Ingest<br/>load_raw.py]
    B --> C[(DuckDB<br/>raw schema)]
    C --> D[dbt: clean<br/>decode + restructure]
    D --> E[dbt: features<br/>derived signals]
    E --> F[Train<br/>scikit-learn + MLflow]
    F --> G[Serve<br/>FastAPI + Docker]
    E --> H[Monitor<br/>Evidently drift]
    F --> I[Audit<br/>SHAP + Fairlearn]

    style A fill:#f0f0f0,stroke:#333
    style C fill:#fff3cd,stroke:#856404
    style G fill:#d1ecf1,stroke:#0c5460
```

Each stage produces a tested, inspectable artefact: raw data lands in DuckDB,
dbt builds the clean and feature layers with declared data tests, training
logs experiments to MLflow and saves a chosen model, and the model is then
served through a small containerised API. Drift monitoring runs against the
feature table; the fairness audit runs against the trained model.
## What's in here

The pipeline is built in six stages, each producing a tested, runnable artefact.

### 1. Data pipeline — DuckDB + dbt
The German Credit dataset (1,000 real applications from UCI) is loaded into
DuckDB and transformed through a **medallion** structure: `raw` → `clean` →
`features`. The clean layer decodes the source's cryptic `A11`/`A93`-style
categorical codes into readable labels using the official codebook, and
splits the column that conflates sex with marital status into two separate
fields. The target is flipped at this layer so that `loan_default = 1`
denotes the positive class (a defaulter), matching standard convention. Each
model carries dbt tests covering uniqueness, non-null, and accepted-value
constraints — **11 data tests pass** on every build.

### 2. Training & experiment tracking — scikit-learn + MLflow
Both logistic regression and random forest are trained inside a
`Pipeline(ColumnTransformer → classifier)` and logged to MLflow. Metrics are
chosen for *this* problem rather than defaults: recall and ROC-AUC are the
headline pair, F1 is the stability check, and F2 honours the dataset's 5:1
cost asymmetry (misclassifying a defaulter as good is five times worse than
the reverse, per the original UCI cost matrix). Model choice is justified
below.

### 3. Serving — FastAPI + Docker
The chosen model is wrapped in a small FastAPI service exposing `/health`
and `/predict`. The decision threshold is a query parameter, not a hard-coded
constant, so callers can tune the operating point without retraining. The
service is containerised with a small Dockerfile that uses a separate
`requirements-serving.txt` — the runtime image deliberately does not include
training-time or analysis tooling.

### 4. Monitoring — Evidently
A drift script compares a reference slice of the feature table against a
"current" sample, producing an HTML report per feature with statistical
tests. To demonstrate the detector actually responds to real change, the
script runs **two comparisons** in one go: one against an unshifted sample
(expect: little drift) and one against a deliberately shifted sample
(expect: clear drift). The contrast — ~9% drift on the unshifted run, ~30%
on the shifted run — is what proves the system works.

### 5. Fairness & explainability — SHAP + Fairlearn
SHAP values are computed against the trained linear model and aggregated
back to original feature level (rather than left as one-hot columns).
Fairlearn produces per-group metrics across `sex`, `age_band`, and
`is_foreign_worker`, with demographic-parity and equalised-odds differences.
Findings, including a real disparity on age, are summarised below.

### 6. Continuous integration — GitHub Actions
A workflow runs on every push: spins up a fresh Linux machine, installs
dependencies, runs the ingestion and `dbt build` (all 11 data tests), then
runs two pytest smoke tests confirming the feature table is valid and a
model can be trained on it. **CI status: ✅ passing.**
## Quickstart

Reproduce the pipeline from a clean clone. Tested on Python 3.12.

```bash
# 1. Clone and enter the project
git clone https://github.com/VansheekaPachauree/loan-default-mlops.git
cd loan-default-mlops

# 2. Create an isolated environment and install the full toolchain
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-ci.txt

# 3. Build the data pipeline (ingestion + dbt models + 11 tests)
python src/loan_default/ingest/load_raw.py
cd transform && dbt build && cd ..

# 4. Train the models and log to MLflow
pip install mlflow              # only needed for training/tracking
python src/loan_default/train_models.py
mlflow ui                       # http://localhost:5000

# 5. Serve the chosen model
pip install fastapi "uvicorn[standard]"
uvicorn loan_default.serve_api:app --app-dir src
# then open http://localhost:8000/docs to send a test prediction

# 6. (Optional) Run the audit and drift report
pip install shap fairlearn evidently
python src/loan_default/audit_model.py
python src/loan_default/monitor_drift.py
```

Or build and run the API in a container instead:

```bash
docker build -t loan-default-api .
docker run -p 8000:8000 loan-default-api
# http://localhost:8000/docs
```
## Model selection

The model in production is **logistic regression**, chosen against a Random
Forest baseline on metrics matched to the problem's cost structure rather
than to a leaderboard.

The German Credit dataset ships with an explicit cost matrix: classifying a
defaulter as good is treated as **five times worse** than classifying a good
customer as bad. That asymmetry pulls the evaluation toward **recall** (catching
defaulters) over precision (avoiding false flags). Accuracy, in particular, is
misleading here — the data is 70/30, so a model that flags everyone as good
scores 70% accuracy while catching zero defaulters.

Both models were trained inside the same preprocessing pipeline with
`class_weight="balanced"` and evaluated on a 25% stratified hold-out:

| Metric             | Logistic Regression | Random Forest |
| :----------------- | ------------------: | ------------: |
| Accuracy           |               0.732 |     **0.756** |
| Precision          |               0.536 |     **0.667** |
| ROC-AUC            |               0.803 |     **0.811** |
| **Recall**         |           **0.787** |         0.373 |
| **F1**             |           **0.638** |         0.479 |
| **F2** (recall-weighted) | **0.720** |         0.409 |

A leaderboard ranked by accuracy or precision picks Random Forest. On
recall, F1, and F2 — the metrics this problem's cost structure actually
asks for — logistic regression wins clearly. Random Forest's slightly
higher ROC-AUC indicates it ranks risk marginally better; the gap on
recall is therefore an **operating-point** issue (the default 0.5 threshold
is too conservative for this problem) rather than a fundamental model
deficiency. Threshold tuning on Random Forest is documented under "Next
improvements" below.

Logistic regression also wins on a second axis that matters in credit
scoring specifically: **transparency**. Its coefficients give per-feature
contributions to each decision directly — the kind of explanation
regulators expect when an applicant is declined ("adverse action
reasoning"). That property mattered to the choice, not just the metrics.
## Fairness & explainability

The trained model is audited on two axes: *what it relies on* (SHAP) and
*how it treats demographic groups* (Fairlearn). Outputs are saved under
`monitoring/audit/`.

### What the model relies on (SHAP)

SHAP values are aggregated from one-hot transformed columns back to their
original features. The model's top drivers — `checking_status`, `purpose`,
`credit_history`, `savings_status`, `duration_months` — are economically
sensible features a credit officer would also weight heavily. 

![SHAP beeswarm — feature impact on default probability](monitoring/audit/shap_summary.png)

Each row is one feature; each dot is one applicant. Position shows how much
that feature pushed the prediction toward (right) or away from (left) a
default classification; colour shows whether the feature value was high (red)
or low (blue). The plot makes the model's logic legible: longer loan
durations push toward default, higher savings push away, and so on.

Notably, **sex
does not appear in the top features**: the model is not relying on it
directly. **Age band**, however, does appear in the top ten and shows up in
the fairness results below — a fact worth keeping in view together.

### Group fairness (Fairlearn)

Per-group recall, precision, F1 and selection rate are computed across
`sex`, `age_band`, and `is_foreign_worker`, alongside demographic-parity
difference (DPD) and equalised-odds difference (EOD).

| Attribute           |   DPD |   EOD | Note                                    |
| :------------------ | ----: | ----: | :-------------------------------------- |
| Sex                 | 0.134 | 0.155 | Female applicants flagged 50% vs male 37% |
| Age band            | 0.457 | 0.420 | Under-25s flagged 65% vs 45–59s 19%     |
| Is foreign worker   | 0.292 | 0.238 | Small non-foreign sample (n=8): caveat  |

Three findings worth being explicit about:

**Sex disparity is indirect.** Sex is not in the model's top SHAP features,
but a 13% selection-rate gap exists. The model is picking up sex *through
correlated features* — `marital_status` is a leading candidate, given the
source data conflated marital status with sex into a single column.
Removing a protected attribute from training is not sufficient when
correlated features carry the signal; this is the canonical illustration of
that fact in a real audit.

**Age disparity is direct and large.** Age band is sixth in the SHAP
ranking and shows the biggest selection-rate gap in the audit. The
disparity reflects a real base-rate difference — under-25s in this data
default at ~41% versus ~23% for the 35–44 group — but age is a legally sensitive characteristic in many lending and regulatory contexts. The model is *predictive* in
a *protected* dimension, which is the classic credit-scoring tension. The
honest position: surface this for the business team to decide on, rather
than apply a mitigation silently.

**Foreign-worker finding is suggestive but undercut by sample size.** Only
8 non-foreign-workers landed in the test split. The 29% DPD is reported for
completeness, but a serious audit would need more data before acting on it.
Knowing when a number is unreliable is part of the audit, not separate
from it.

No mitigation has been applied in this version. Mitigation options
(reweighting, post-hoc threshold adjustment per group, removing age as a
feature) are documented under "Next improvements" below; the appropriate
choice depends on business and regulatory context.
## Known limitations & next improvements

This project is a complete lifecycle demonstration, not a production-ready
deployment. The distinctions worth being explicit about:

### Limitations (deliberate scope)

- **Dataset.** The German Credit data is real but dated (1994) and small
  (1,000 rows). It is sufficient to exercise the full lifecycle but would
  need to be replaced with current, larger data before any real lending
  decision could be supported.
- **Drift monitoring runs against a held-back slice**, not a live stream of
  predictions. In production, the "current" data would come from a store of
  served predictions collected over time. The script's shape is correct;
  only the data source would change.
- **No mitigation has been applied** to the fairness disparities surfaced
  in the audit. Mitigation is a decision that requires business and
  regulatory input; this version surfaces the disparities and stops there.
- **MLflow uses the file-store backend**, which works fine locally but is
  deprecated in newer versions; a SQL backend (SQLite or Postgres) is the
  long-term direction.

### Next improvements (in priority order)

1. **Threshold tuning on Random Forest.** RF's slightly higher AUC suggests
   recall could be rescued by lowering the decision threshold below 0.5.
   Tuning would let the two models be compared at *each model's best
   operating point*, not at a default cutoff.
2. **A fairness mitigation experiment.** Try post-hoc threshold adjustment
   per age group, and separately try removing age as a training feature
   entirely. Compare the recall/F1/fairness trade-offs in MLflow alongside
   the baseline. This turns the audit from "I measured it" into "I
   measured it and tested options."
3. **MLflow SQL backend.** Switch tracking to `sqlite:///mlflow.db` to
   silence the deprecation warning and unlock the features the file store
   doesn't support.
4. **A model-registry pattern.** Replace the joblib-to-fixed-path approach
   with MLflow's model registry: promote a tagged model version, and have
   the serving container load by tag rather than by file. This is the
   pattern that makes "roll back to the previous model" a one-line
   operation instead of a code change.
5. **Cross-validation.** The current evaluation is a single 75/25 stratified
   split; a 5-fold CV with the same metrics would tighten the confidence
   intervals on the model-selection decision.
6. **Hyperparameter tuning.** Both models use sensible defaults; neither
   was tuned. A small grid search over class weight, regularisation, and
   RF depth would likely lift performance.

None of these are blockers for the current scope. Each is a documented
next step that would be the natural focus of a follow-on sprint.
## Tech stack

| Concern                      | Tool                          |
| :--------------------------- | :---------------------------- |
| Analytical store             | DuckDB                        |
| Data transformations & tests | dbt (dbt-duckdb)              |
| Modelling                    | scikit-learn (LogReg, RF)     |
| Experiment tracking          | MLflow                        |
| Model serving                | FastAPI + Uvicorn             |
| Containerisation             | Docker                        |
| Data-drift monitoring        | Evidently                     |
| Explainability               | SHAP                          |
| Fairness assessment          | Fairlearn                     |
| Continuous integration       | GitHub Actions                |
| Language                     | Python 3.12                   |