@echo off
setlocal
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "PYTHONUTF8=1"
if not defined NLP_PYTHON set "NLP_PYTHON=C:\Program Files\python\Python312\python.exe"
if not exist "%NLP_PYTHON%" set "NLP_PYTHON=python"
echo [IMDB] Frozen embedding comparison on saved validation predictions.
"%NLP_PYTHON%" -B -u -X faulthandler src\frozen_fusion.py
if not "%errorlevel%"=="0" goto fail
echo [IMDB] Completed. Open result\frozen_fusion\report.md or summary.csv.
pause
exit /b 0
:fail
echo [IMDB] Comparison failed. Check the message above and close any open result CSV files.
pause
exit /b 1
