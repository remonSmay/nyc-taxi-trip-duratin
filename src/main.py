from data import load_data, prepare_data, define_features, build_preprocessor
from eval import evaluate_model
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
import pandas as pd
def run_pipeline(train_path, val_path):
    train_df = prepare_data(load_data(train_path))
    val_df = prepare_data(load_data(val_path))

    numeric_features, categorical_features = define_features()
    features = categorical_features + numeric_features

    preprocessor = build_preprocessor(numeric_features, categorical_features)

    pipeline = Pipeline([
        ('transform', preprocessor),
        ('regressor', Ridge(alpha=1))
    ])

    model = pipeline.fit(train_df[features], train_df['log_trip_duration'])

    evaluate_model(model, train_df, features, 'Train')
    evaluate_model(model, val_df, features, 'Validation')

if __name__ == '__main__':
    run_pipeline(
        train_path='trip-duraction/data/train.csv',
        val_path='trip-duraction/data/val.csv'
    )
