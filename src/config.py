from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "aqi_data.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "cleaned_aqi.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model_bundle.joblib"
REPORTS_DIR = BASE_DIR / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"
SUMMARY_REPORT_PATH = REPORTS_DIR / "analysis_summary.txt"
TEACHER_GUIDE_PATH = REPORTS_DIR / "teacher_explanation.md"

FEATURE_COLUMNS = [
    "pm25",
    "pm10",
    "no2",
    "so2",
    "co",
    "o3",
    "temperature",
    "humidity",
    "wind_speed",
]

TARGET_COLUMN = "aqi"
