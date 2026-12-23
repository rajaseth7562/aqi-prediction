# AQI Prediction System Project Report

## 1. Introduction

Air pollution is one of the major environmental problems affecting public health. The Air Quality Index, or AQI, is used to measure the quality of air based on the concentration of pollutants. This project builds a machine learning system that predicts AQI using pollutant and weather parameters.

## 2. Problem Statement

The aim of this project is to predict AQI from environmental input values such as PM2.5, PM10, NO2, SO2, CO, O3, temperature, humidity, and wind speed.

## 3. Objectives

- To collect and preprocess AQI-related data
- To train machine learning regression models
- To compare models using evaluation metrics
- To predict AQI for new environmental conditions
- To present the result through an interactive dashboard

## 4. Dataset Description

The system uses a dataset with the following columns:

- `pm25`
- `pm10`
- `no2`
- `so2`
- `co`
- `o3`
- `temperature`
- `humidity`
- `wind_speed`
- `aqi`

If a real dataset is not available, the project can generate a synthetic dataset for demonstration and testing.

## 5. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib
- Seaborn
- Streamlit

## 6. Methodology

### 6.1 Data Preprocessing

- Load raw AQI dataset
- Standardize column names
- Select required features
- Remove duplicate records
- Convert values into numeric form
- Handle missing values using median filling

### 6.2 Exploratory Data Analysis

- AQI distribution analysis
- Correlation heatmap between features and AQI
- Scatter plots for PM2.5 vs AQI and PM10 vs AQI

### 6.3 Model Training

Three regression models are used:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

The dataset is divided into training and testing sets. Each model is trained and evaluated, and the best-performing model is saved.

### 6.4 Model Evaluation

The system evaluates the models using:

- MAE
- MSE
- RMSE
- R2 Score

## 7. Project Architecture

```text
Raw Data
   ↓
Preprocessing
   ↓
EDA and Visualization
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Best Model Saved
   ↓
Prediction Module
   ↓
Streamlit Dashboard
```

## 8. Output

The system provides:

- Predicted AQI value
- AQI category
- Model performance metrics
- Graphical analysis
- Teacher-friendly dashboard

## 9. Results

According to the current run of the system:

- Best model: `linear_regression`
- MAE: `8.3314`
- MSE: `112.2765`
- RMSE: `10.5961`
- R2 Score: `0.9509`

These results show that the model is able to predict AQI with good accuracy on the available dataset.

## 10. Applications

- Pollution monitoring
- Educational machine learning demonstration
- Smart city environmental analytics
- Public health awareness systems

## 11. Limitations

- Accuracy depends on the quality of the dataset
- Synthetic data is only for demonstration and not for real-world deployment
- More features such as city, date, rainfall, and traffic intensity can improve the system

## 12. Future Scope

- Use a real government or IoT dataset
- Add time-series forecasting
- Deploy the project online
- Add city-wise AQI comparison
- Build alerts for high pollution conditions

## 13. Conclusion

The AQI Prediction System is a complete machine learning project that performs data preprocessing, model training, evaluation, and prediction. It also includes visualization and a Streamlit dashboard for user interaction. The project demonstrates how machine learning can be applied to solve environmental problems in a practical and understandable way.
