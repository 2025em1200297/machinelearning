# Option A: Telco customer churn | Mini production ML system

Python 3.11 recommended. This is a **batch** classification workflow. No synthetic event dates are created: the supplied cross-sectional dataset has no observation timestamp, so stratified 60/20/20 splitting is used instead of an invalid temporal split.

## Setup
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce training and evaluation
```bash
python -m src.train --data data/Telco_Cust_Churn.xls --out artifacts
python -m serving.predict_batch --input artifacts/test_unseen.csv --output results/predictions.csv
python -m serving.benchmark --input artifacts/test_unseen.csv --output results/benchmark_predictions.csv --runs 10
python -m pytest -q
```

## Files
- `src/data_pipeline.py`: ingestion, TotalCharges cleaning, stratified partitions.
- `src/train.py`: train-only preprocessing, prior dummy baseline, class-weighted logistic regression, validation threshold selection, untouched test evaluation and artifact export.
- `src/evaluate.py`: PR-AUC (average precision), recall at precision >=0.70, F1-macro, confusion matrix.
- `serving/predict_batch.py`: file-to-file vectorized scoring with customerID and clear validation errors.
- `serving/benchmark.py`: repeated full-batch throughput measurement.
- `tests/test_system.py`: split integrity, scoring, missing data, unknown categories, extreme values, malformed input.
- `artifacts/churn_pipeline.joblib`: fitted preprocessing and model in one deployable bundle.
- `artifacts/metrics.json`: reproducible numerical evaluation.

## Scoring contract
CSV or XLS input requires `customerID` plus all training feature columns, without `Churn`. Missing feature *values* are imputed; missing *columns*, missing/duplicate IDs are rejected. Extra columns are ignored. Unknown categories use OneHotEncoder(handle_unknown='ignore'). Numeric invalid values are coerced to missing and imputed. Extremely large but finite numeric values are accepted; production policy should separately constrain such outliers.

Output: `customerID,churn_probability,predicted_churn`.

## Failure behavior and privacy
Fail closed: invalid files or unavailable model raise a clear error, produce no new scoring output, and log failure to caller; do not silently guess churn probabilities. No customer names, addresses, or phone numbers are used. Treat IDs as sensitive operational identifiers; protect exports and restrict retention.

## Publication and LMS submission
Publish this repository to a **public** GitHub/GitLab repository, then replace the repository-publication notice in the accompanying PDF with the actual clickable URL on the title page and Section 6. Submit **only the PDF** via LMS; the ZIP is a handoff artifact for publishing the code, not an LMS upload.
