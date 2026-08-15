# NYC Taxi Trip Duration Prediction

Predict taxi trip duration in New York City using structured trip metadata, time-based features, geospatial distance features, and a scikit-learn regression pipeline.

## Overview

This project builds a machine learning workflow for estimating taxi ride duration from pickup/dropoff coordinates, pickup time, passenger count, and vendor metadata. The current model trains on the log-transformed trip duration target and evaluates performance with RMSE and R2.

The pipeline is intentionally compact and easy to inspect:

- Load train and validation CSV files.
- Clean and transform raw trip records.
- Engineer time and distance features.
- Encode categorical features and scale/expand numeric features.
- Train a Ridge regression model.
- Report train and validation metrics.

## Project Structure

```text
trip-duraction/
├── data/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── notebooks/
│   ├── EDA_Trip_taxi.ipynb
│   ├── Eda.ipynb
│   └── report.html
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── eval.py
│   └── main.py
├── requirements.txt
└── README.md
```

## Data

The dataset contains NYC taxi trip records with fields such as:

- `pickup_datetime`
- `passenger_count`
- `pickup_longitude`, `pickup_latitude`
- `dropoff_longitude`, `dropoff_latitude`
- `vendor_id`
- `store_and_fwd_flag`
- `trip_duration`

Current local split sizes:

| File | Rows including header |
| --- | ---: |
| `data/train.csv` | 1,000,001 |
| `data/val.csv` | 229,320 |
| `data/test.csv` | 229,323 |

## Feature Engineering

The preprocessing logic in `src/data.py` creates:

- Calendar features from `pickup_datetime`: `dayofweek`, `month`, `hour`, and `dayofyear`.
- Log target: `log_trip_duration = log1p(trip_duration)`.
- Haversine distance between pickup and dropoff points.
- Approximate Manhattan distance.
- Bearing angle between pickup and dropoff points.
- Average trip speed derived from distance and trip duration.

The model uses:

- Numeric features: coordinates, distance features, bearing, and speed.
- Categorical features: pickup calendar features and passenger count.

## Model Pipeline

The training pipeline in `src/main.py` uses scikit-learn:

- `OneHotEncoder` for categorical features.
- `PolynomialFeatures(degree=2)` for numeric feature interactions.
- `StandardScaler` for numeric scaling.
- `Ridge(alpha=1)` as the regression model.

Evaluation is handled in `src/eval.py` and reports:

- RMSE on the log-duration target.
- R2 score.

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

From the project root, run the training pipeline with explicit data paths:

```bash
PYTHONPATH=src python -c "from main import run_pipeline; run_pipeline('data/train.csv', 'data/val.csv')"
```

Alternatively, run the script from the parent directory because `src/main.py` currently contains paths prefixed with `trip-duraction/`:

```bash
cd ..
python trip-duraction/src/main.py
```

## Notebooks

The `notebooks/` directory contains exploratory analysis and a generated HTML report. Use these files to inspect distributions, trip patterns, feature relationships, and modeling assumptions before changing the pipeline.

## Development Notes

- The target is modeled as `log_trip_duration`, so RMSE is reported in log-duration space.
- `test.csv` is present but is not used by the current training entrypoint.
- The feature pipeline currently includes `speed`, which is derived from the target duration. This can be useful for analysis, but it introduces target leakage if used for real prediction. Remove it before using the model in a production or competition-style inference setting.
- The model is not persisted to disk yet. Add `joblib` or `pickle` serialization if trained artifacts need to be reused.

## Possible Improvements

- Remove target-leaking features from the predictive feature set.
- Add a clean CLI with configurable train, validation, and output paths.
- Save trained models and preprocessing artifacts.
- Add cross-validation and experiment tracking.
- Compare Ridge regression with tree-based models such as Random Forest, XGBoost, LightGBM, or CatBoost.
- Add automated tests for feature engineering and evaluation functions.
