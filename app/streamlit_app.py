from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import PLOTS_DIR, PROCESSED_DATA_PATH, SUMMARY_REPORT_PATH, TEACHER_GUIDE_PATH
from src.predict import load_model_bundle, predict_aqi


st.set_page_config(page_title="AQI Prediction System", page_icon="AQI", layout="wide")

st.markdown(
    """
    <style>
    .hero {
        padding: 1.2rem 1.4rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #d9f0ff 0%, #f4fbf3 55%, #fff3dc 100%);
        border: 1px solid rgba(47, 79, 79, 0.12);
        margin-bottom: 1rem;
    }
    .hero h1 {
        margin: 0;
        color: #17324d;
        font-size: 2.2rem;
    }
    .hero p {
        margin: 0.55rem 0 0 0;
        color: #35546e;
        font-size: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>AQI Prediction Dashboard</h1>
        <p>Predict air quality from pollutant and weather inputs, then show supporting charts and model details for your project demo.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

bundle = None
try:
    bundle = load_model_bundle()
except FileNotFoundError:
    st.warning("Model not found yet. Run `python main.py train` first.")

dataset = pd.read_csv(PROCESSED_DATA_PATH) if PROCESSED_DATA_PATH.exists() else None

with st.sidebar:
    st.header("Input Values")
    pm25 = st.number_input("PM2.5", min_value=0.0, value=80.0)
    pm10 = st.number_input("PM10", min_value=0.0, value=120.0)
    no2 = st.number_input("NO2", min_value=0.0, value=35.0)
    so2 = st.number_input("SO2", min_value=0.0, value=20.0)
    co = st.number_input("CO", min_value=0.0, value=1.2)
    o3 = st.number_input("O3", min_value=0.0, value=40.0)
    temperature = st.number_input("Temperature", value=30.0)
    humidity = st.number_input("Humidity", min_value=0.0, max_value=100.0, value=55.0)
    wind_speed = st.number_input("Wind Speed", min_value=0.0, value=10.0)
    submitted = st.button("Predict AQI", type="primary", use_container_width=True)

input_payload = {
    "pm25": pm25,
    "pm10": pm10,
    "no2": no2,
    "so2": so2,
    "co": co,
    "o3": o3,
    "temperature": temperature,
    "humidity": humidity,
    "wind_speed": wind_speed,
}

left_col, right_col = st.columns([1.1, 0.9])

with left_col:
    st.subheader("Prediction")
    if submitted and bundle is not None:
        result = predict_aqi(input_payload)
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Predicted AQI", result["predicted_aqi"])
        metric_col2.metric("Category", result["category"])
        metric_col3.metric("Model", result["model_name"].replace("_", " ").title())

        st.caption("Current input values")
        st.dataframe(pd.DataFrame([input_payload]), use_container_width=True, hide_index=True)
    else:
        st.info("Enter the values in the sidebar and click Predict AQI.")

    if bundle is not None:
        st.subheader("Model Performance")
        metrics = bundle.get("metrics", {})
        perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)
        perf_col1.metric("MAE", f"{metrics.get('mae', 0):.2f}")
        perf_col2.metric("MSE", f"{metrics.get('mse', 0):.2f}")
        perf_col3.metric("RMSE", f"{metrics.get('rmse', 0):.2f}")
        perf_col4.metric("R2 Score", f"{metrics.get('r2', 0):.3f}")

    if dataset is not None:
        st.subheader("Dataset Preview")
        st.dataframe(dataset.head(10), use_container_width=True)

with right_col:
    st.subheader("Project Snapshot")
    if dataset is not None:
        snap_col1, snap_col2, snap_col3 = st.columns(3)
        snap_col1.metric("Rows", len(dataset))
        snap_col2.metric("Columns", len(dataset.columns))
        snap_col3.metric("Average AQI", f"{dataset['aqi'].mean():.2f}")

    if SUMMARY_REPORT_PATH.exists():
        st.subheader("Analysis Summary")
        st.text(SUMMARY_REPORT_PATH.read_text(encoding="utf-8"))

    if TEACHER_GUIDE_PATH.exists():
        with st.expander("Teacher Viva Explanation"):
            st.markdown(TEACHER_GUIDE_PATH.read_text(encoding="utf-8"))

st.subheader("Visual Analysis")
plot_col1, plot_col2 = st.columns(2)
plot_paths = [
    PLOTS_DIR / "correlation_heatmap.png",
    PLOTS_DIR / "aqi_distribution.png",
    PLOTS_DIR / "pm25_vs_aqi.png",
    PLOTS_DIR / "pm10_vs_aqi.png",
]

for index, plot_path in enumerate(plot_paths):
    target_col = plot_col1 if index % 2 == 0 else plot_col2
    with target_col:
        if plot_path.exists():
            st.image(str(plot_path), use_container_width=True)
        else:
            st.warning(f"Missing chart: {plot_path.name}. Run `python main.py analyze`.")

st.subheader("How To Present This Project")
st.markdown(
    """
    1. Explain the problem: AQI prediction helps estimate air pollution levels.
    2. Mention the inputs: pollutants and weather values.
    3. Describe the workflow: preprocessing, training, evaluation, prediction.
    4. Show the model metrics and charts.
    5. Demo a live prediction through the sidebar inputs.
    """
)
