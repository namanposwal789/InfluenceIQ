@echo off
REM InfluenceIQ: starts the Flask API and Streamlit app. Ctrl+C stops both.
cd /d "%~dp0"
python run_app.py
if errorlevel 1 pause
