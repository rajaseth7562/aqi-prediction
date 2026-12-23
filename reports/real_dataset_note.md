# Real Dataset Note

## Current Dataset

At the moment, the project can automatically generate a synthetic demo dataset if no real AQI dataset is found.

## How To Use A Real Dataset

1. Place your CSV file at `data/raw/aqi_data.csv`
2. Make sure the file contains these columns:

```text
pm25, pm10, no2, so2, co, o3, temperature, humidity, wind_speed, aqi
```

3. Run:

```bash
python main.py train
python main.py analyze
```

## Important Note

If your real dataset uses slightly different column names, they should be renamed to match the expected names before training.

## Better Datasets Improve Results

Using a real dataset from Kaggle, government air quality portals, or sensor data sources will make the project more realistic and stronger for submission.
