@echo off
title Customer Feedback Analyzer
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
  echo Manca l'ambiente Python: segui le istruzioni del README.
  pause
  exit /b 1
)
echo Carico i modelli: tra un minuto o due l'app si apre nel browser.
echo Per chiudere l'app chiudi questa finestra.
echo.
".venv\Scripts\python.exe" app.py --open
pause
