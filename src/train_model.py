from __future__ import annotations

from pprint import pprint

import joblib
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import FEATURE_COLUMNS, MODEL_PATH, TARGET_COLUMN
from src.data_preprocessing import preprocess_data
from src.evaluate_model import evaluate_predictions


def build_candidate_models() -> dict:
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }


def make_pipeline(model) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )


def run_training() -> None:
    df = preprocess_data()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    best_name = None
    best_pipeline = None
    best_metrics = None

    print("Model evaluation results:")
    for name, model in build_candidate_models().items():
        pipeline = make_pipeline(model)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = evaluate_predictions(y_test, predictions)
        print(f"\n{name}")
        pprint(metrics)

        if best_metrics is None or metrics["rmse"] < best_metrics["rmse"]:
            best_name = name
            best_pipeline = pipeline
            best_metrics = metrics

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": best_name,
            "pipeline": best_pipeline,
            "metrics": best_metrics,
            "features": FEATURE_COLUMNS,
        },
        MODEL_PATH,
    )

    print(f"\nBest model saved: {best_name}")
    pprint(best_metrics)
    print(f"Saved to: {MODEL_PATH}")
