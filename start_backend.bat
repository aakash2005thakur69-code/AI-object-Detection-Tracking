@echo off
REM Run from the project root. Activates ./venv if present.
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
python run_backend.py
