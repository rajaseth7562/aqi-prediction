# AQI Prediction System

This project predicts the Air Quality Index (AQI) using machine learning based on pollutant and weather-related features.

## Features

- Data preprocessing pipeline
- Synthetic demo dataset generator
- Model training and evaluation
- Saved model bundle for reuse
- Command-line prediction
- Streamlit web interface
- Automatic EDA charts and project summary report

## Project Structure

```text
aqi-prediction-system/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── processed/
│   └── raw/
├── models/
├── notebooks/
├── reports/
├── src/
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── eda_report.py
│   ├── demo_data.py
│   ├── evaluate_model.py
│   ├── predict.py
│   ├── train_model.py
│   └── utils.py
├── main.py
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Run Training

```bash
python main.py train
```

## Generate Analysis Report

```bash
python main.py analyze
```

This creates charts and teacher-friendly project notes inside the `reports/` folder.

## Submission Files

The `reports/` folder includes:

- `project_report.md`
- `presentation_script.md`
- `viva_questions.md`
- `short_speeches.md`
- `demo_checklist.md`
- `real_dataset_note.md`
- `teacher_explanation.md`
- `analysis_summary.txt`
- generated charts in `reports/plots/`

If no dataset is found in `data/raw/aqi_data.csv`, the project generates a demo dataset automatically.

## Run Prediction

```bash
python main.py predict --pm25 120 --pm10 180 --no2 40 --so2 22 --co 1.4 --o3 35 --temperature 31 --humidity 58 --wind_speed 12
```

## Run Streamlit App

```bash
python -m streamlit run app/streamlit_app.py
```

## One-Click Launch

You can also start the app by double-clicking:

```text
run_aqi_app.bat
```

## Using Your Own Dataset

Place your dataset at `data/raw/aqi_data.csv`.

Expected columns:

```text
pm25, pm10, no2, so2, co, o3, temperature, humidity, wind_speed, aqi
```

## How To Explain This Project

This is a supervised machine learning project that learns the relationship between air pollutants, weather conditions, and AQI. The system preprocesses data, trains multiple regression models, compares their performance, and uses the best model for prediction.
