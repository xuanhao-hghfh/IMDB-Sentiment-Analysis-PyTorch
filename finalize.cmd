@echo off
setlocal
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "PYTHONUTF8=1"
if not defined NLP_PYTHON set "NLP_PYTHON=C:\Program Files\python\Python312\python.exe"
if not exist "%NLP_PYTHON%" set "NLP_PYTHON=python"
if /I "%~1"=="--check" goto check
if not "%~1"=="" goto usage
if exist "result\final\complete.json" goto report
if not exist "result\deep\selection.json" goto missing
if not exist "result\extended\selection.json" goto missing_extended
if not exist "result\frozen_fusion\analysis.json" goto missing_frozen
echo [IMDB] Official test - six fixed results in one pass.
echo   1-3  P2 logistic regression, tuned TextCNN, BiLSTM
echo   A    50%% tuned CNN  + 50%% BiLSTM
echo   B    50%% frozen CNN + 50%% BiLSTM
echo   C    25%% frozen CNN + 25%% tuned CNN + 50%% BiLSTM
echo Each network family uses five seeds in the ensembles.
echo The official test set is for final evaluation only. Do not tune after this step.
choice /C YN /M "Are model selection and tuning complete? Run the locked evaluation"
if not "%errorlevel%"=="1" exit /b 2
"%NLP_PYTHON%" -B -u -X faulthandler src\final_eval.py --confirm --frozen
if not "%errorlevel%"=="0" goto fail

:report
if exist "result\report\IMDB_final.docx" goto success
"%NLP_PYTHON%" -B -u src\course_report.py --output result\report\IMDB_final.docx
if not "%errorlevel%"=="0" goto fail
:success
echo [IMDB] Check result\final\summary.csv and result\report\IMDB_final.docx.
pause
exit /b 0

:check
"%NLP_PYTHON%" -B -u -X faulthandler src\final_eval.py --check --frozen
exit /b %errorlevel%

:usage
echo Usage: finalize.cmd [--check]
exit /b 2

:missing
echo [IMDB] First complete train_night.cmd. No locked selection found.
pause
exit /b 1

:missing_extended
echo [IMDB] Finish train_extended.cmd first. No locked ensemble found.
pause
exit /b 1

:missing_frozen
echo [IMDB] First run run_frozen_fusion.cmd to compare A, B and C on validation.
pause
exit /b 1

:fail
echo [IMDB] Inspect errors above. After fixing the issue rerun finalize.cmd to resume.
pause
exit /b 1
