# AQI Prediction System Presentation Script

## Slide 1: Title

Good morning. My project title is AQI Prediction System Using Machine Learning.

## Slide 2: Introduction

Air pollution has become a serious issue in many cities. The Air Quality Index, or AQI, helps us understand how polluted the air is. My project predicts AQI using machine learning based on pollutant and weather data.

## Slide 3: Problem Statement

The problem I am solving is how to estimate AQI from air pollutant values such as PM2.5, PM10, NO2, SO2, CO, O3, along with weather conditions like temperature, humidity, and wind speed.

## Slide 4: Objective

The objective of this project is to build a system that can take environmental values as input and predict the AQI value as output.

## Slide 5: Workflow

The workflow of the project is:

1. Collect the dataset
2. Preprocess the data
3. Perform exploratory data analysis
4. Train machine learning models
5. Evaluate the models
6. Save the best model
7. Predict AQI using new inputs

## Slide 6: Algorithms Used

I used three regression models:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

Then I compared their performance and selected the best one.

## Slide 7: Evaluation Metrics

I used MAE, MSE, RMSE, and R2 Score to evaluate the models. These metrics help measure how close the predicted AQI values are to the actual AQI values.

## Slide 8: Result

In the current project run, Linear Regression performed best. The model achieved a strong R2 score and low error values, which shows that it can predict AQI effectively on the dataset.

## Slide 9: Dashboard Demo

I built a Streamlit dashboard where the user can enter pollutant and weather values. The system then predicts AQI, shows the AQI category, displays model metrics, and also presents analysis charts.

## Slide 10: Conclusion

This project demonstrates a full machine learning pipeline from data preprocessing to prediction and dashboard deployment. It is useful for understanding how environmental data can be analyzed using machine learning.

## Slide 11: Future Scope

In the future, this project can be improved by using real-time data, city-wise analysis, better models, and deployment for public access.

## Short Ending

Thank you. I am ready to answer questions.
