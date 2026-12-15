@echo off
REM Lance l'application de demonstration VisA (Streamlit).
REM Double-clic suffit : le navigateur s'ouvre sur http://localhost:8501
cd /d "%~dp0"
echo Demarrage de l'application VisA...
python -m streamlit run app\app.py
if errorlevel 1 (
    echo.
    echo Echec du demarrage. Verifie que les dependances sont installees :
    echo     python -m pip install -r app\requirements.txt
    pause
)
