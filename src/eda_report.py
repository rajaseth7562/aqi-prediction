from __future__ import annotations

import os
from pathlib import Path

import joblib
from src.config import (
    BASE_DIR,
    FEATURE_COLUMNS,
    MODEL_PATH,
    PLOTS_DIR,
    SUMMARY_REPORT_PATH,
    TARGET_COLUMN,
    TEACHER_GUIDE_PATH,
)
from src.data_preprocessing import preprocess_data

MPL_CONFIG_DIR = BASE_DIR / ".matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPL_CONFIG_DIR)

import matplotlib.pyplot as plt
import seaborn as sns


def _save_correlation_heatmap(df) -> Path:
    correlation = df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation, annot=True, cmap="YlGnBu", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    output_path = PLOTS_DIR / "correlation_heatmap.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def _save_aqi_distribution(df) -> Path:
    plt.figure(figsize=(9, 5))
    sns.histplot(df[TARGET_COLUMN], bins=30, kde=True, color="#2a9d8f")
    plt.title("AQI Distribution")
    plt.xlabel("AQI")
    plt.ylabel("Frequency")
    output_path = PLOTS_DIR / "aqi_distribution.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def _save_feature_vs_aqi(df, feature_name: str) -> Path:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x=feature_name, y=TARGET_COLUMN, alpha=0.65, color="#e76f51")
    plt.title(f"{feature_name.upper()} vs AQI")
    plt.xlabel(feature_name.upper())
    plt.ylabel("AQI")
    output_path = PLOTS_DIR / f"{feature_name}_vs_aqi.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def _build_summary_text(df, model_details: dict | None) -> str:
    top_correlations = (
        df[FEATURE_COLUMNS + [TARGET_COLUMN]]
        .corr(numeric_only=True)[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(ascending=False)
    )

    lines = [
        "AQI Prediction System - Analysis Summary",
        "=" * 40,
        "",
        f"Dataset rows: {len(df)}",
        f"Dataset columns: {len(df.columns)}",
        f"Average AQI: {df[TARGET_COLUMN].mean():.2f}",
        f"Minimum AQI: {df[TARGET_COLUMN].min():.2f}",
        f"Maximum AQI: {df[TARGET_COLUMN].max():.2f}",
        "",
        "Top positive correlations with AQI:",
    ]

    for feature_name, correlation_value in top_correlations.head(5).items():
        lines.append(f"- {feature_name}: {correlation_value:.3f}")

    lines.extend(
        [
            "",
            "Project workflow:",
            "- Load raw AQI data",
            "- Clean missing and duplicate values",
            "- Train multiple regression models",
            "- Compare metrics and save the best model",
            "- Predict AQI for new pollutant values",
        ]
    )

    if model_details:
        metrics = model_details.get("metrics", {})
        lines.extend(
            [
                "",
                f"Best model: {model_details.get('model_name', 'N/A')}",
                f"MAE: {metrics.get('mae', 0):.4f}",
                f"MSE: {metrics.get('mse', 0):.4f}",
                f"RMSE: {metrics.get('rmse', 0):.4f}",
                f"R2 Score: {metrics.get('r2', 0):.4f}",
            ]
        )

    lines.extend(
        [
            "",
            "Generated charts:",
            "- correlation_heatmap.png",
            "- aqi_distribution.png",
            "- pm25_vs_aqi.png",
            "- pm10_vs_aqi.png",
        ]
    )

    return "\n".join(lines) + "\n"


def _build_teacher_guide() -> str:
    return """# Teacher Explanation Guide

## Project Title
AQI Prediction System Using Machine Learning

## Problem Statement
This project predicts the Air Quality Index using pollutant and weather features such as PM2.5, PM10, NO2, SO2, CO, O3, temperature, humidity, and wind speed.

## Objective
The goal is to estimate AQI from historical environmental data so that air quality can be understood quickly and future conditions can be predicted.

## Project Workflow
1. Collect air quality data.
2. Clean the dataset by removing duplicates and filling missing values.
3. Perform exploratory data analysis to understand patterns.
4. Train multiple machine learning models.
5. Evaluate the models using MAE, MSE, RMSE, and R2 score.
6. Save the best-performing model.
7. Use the model to predict AQI for new inputs.

## Algorithms Used
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

## Input
Pollution and weather values:
- PM2.5
- PM10
- NO2
- SO2
- CO
- O3
- Temperature
- Humidity
- Wind Speed

## Output
- Predicted AQI value
- AQI category such as Good, Moderate, or Severe

## Why This Project Is Useful
- It helps understand pollution levels quickly.
- It can support health awareness and environmental monitoring.
- It demonstrates a full machine learning workflow from raw data to prediction.

## Short Viva Answer
This is a supervised machine learning project for AQI prediction. I used pollutant and weather parameters as input features, cleaned the dataset, trained multiple regression models, compared their performance, and selected the best model for prediction. The system can predict AQI for new data and also provides visual analysis of the dataset.
"""


def generate_analysis_report() -> None:
    df = preprocess_data()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    heatmap_path = _save_correlation_heatmap(df)
    distribution_path = _save_aqi_distribution(df)
    pm25_plot_path = _save_feature_vs_aqi(df, "pm25")
    pm10_plot_path = _save_feature_vs_aqi(df, "pm10")

    model_details = None
    if MODEL_PATH.exists():
        model_details = joblib.load(MODEL_PATH)

    SUMMARY_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_REPORT_PATH.write_text(_build_summary_text(df, model_details), encoding="utf-8")
    TEACHER_GUIDE_PATH.write_text(_build_teacher_guide(), encoding="utf-8")

    print("Analysis artifacts generated successfully.")
    print(f"Summary report: {SUMMARY_REPORT_PATH}")
    print(f"Teacher guide: {TEACHER_GUIDE_PATH}")
    print(f"Plot: {heatmap_path}")
    print(f"Plot: {distribution_path}")
    print(f"Plot: {pm25_plot_path}")
    print(f"Plot: {pm10_plot_path}")
