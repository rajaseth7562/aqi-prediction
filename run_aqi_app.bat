@echo off
cd /d "%~dp0"

echo Starting AQI Prediction System...
echo.
echo If the browser does not open automatically, use:
echo http://localhost:8501
echo.

python -m streamlit run app/streamlit_app.py

pause
