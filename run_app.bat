@echo off
title Customer Analytics Platform
echo ============================================================
echo Starting Streamlit Platform via Virtual Environment...
echo ============================================================
"%~dp0venv\Scripts\streamlit.exe" run "%~dp0app.py"
pause
