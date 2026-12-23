from __future__ import annotations

import joblib
import pandas as pd

from src.config import FEATURE_COLUMNS, MODEL_PATH
from src.utils import get_aqi_category


def load_model_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run `python main.py train` first."
        )
    return joblib.load(MODEL_PATH)


def predict_aqi(input_data: dict) -> dict:
    bundle = load_model_bundle()
    pipeline = bundle["pipeline"]
    frame = pd.DataFrame([input_data], columns=FEATURE_COLUMNS)
    prediction = float(pipeline.predict(frame)[0])
    return {
        "predicted_aqi": round(prediction, 2),
        "category": get_aqi_category(prediction),
        "model_name": bundle["model_name"],
    }


def predict_from_args(args) -> None:
    input_data = {
        "pm25": args.pm25,
        "pm10": args.pm10,
        "no2": args.no2,
        "so2": args.so2,
        "co": args.co,
        "o3": args.o3,
        "temperature": args.temperature,
        "humidity": args.humidity,
        "wind_speed": args.wind_speed,
    }
    result = predict_aqi(input_data)
    print(f"Predicted AQI: {result['predicted_aqi']}")
    print(f"AQI Category: {result['category']}")
    print(f"Model Used: {result['model_name']}")
