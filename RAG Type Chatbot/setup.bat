@echo off
echo ============================================
echo  RAG KB Quality Auditor - Setup
echo ============================================
echo.

echo [1/3] Creating virtual environment...
python -m venv venv
call venv\Scripts\activate.bat

echo.
echo [2/3] Installing dependencies...
pip install -r requirements.txt

echo.
echo [3/3] Launching dashboard...
streamlit run app.py

pause
