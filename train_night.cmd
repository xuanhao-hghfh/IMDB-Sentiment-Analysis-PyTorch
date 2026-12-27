@echo off
setlocal
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "PYTHONUTF8=1"
if not defined NLP_PYTHON set "NLP_PYTHON=C:\Program Files\python\Python312\python.exe"
if not exist "%NLP_PYTHON%" set "NLP_PYTHON=python"
if /i "%~1"=="--smoke" goto smoke
if not "%~1"=="" goto usage
echo [IMDB] Training on CUDA. See result\deep\run.log for progress.
"%NLP_PYTHON%" -B -u -X faulthandler src\deep_runner.py --train
if not "%errorlevel%"=="0" goto fail
if exist "result\report\IMDB_validation.docx" goto success
"%NLP_PYTHON%" -B -u src\course_report.py --output result\report\IMDB_validation.docx
if not "%errorlevel%"=="0" goto report_error
:success
echo [IMDB] Training finished. Check result\deep\summary.csv and result\report\IMDB_validation.docx.
echo Official test data has not been used by this command.
pause
exit /b 0

:smoke
"%NLP_PYTHON%" -B -u -X faulthandler src\deep_runner.py --smoke
exit /b %errorlevel%

:usage
echo Usage: train_night.cmd [--smoke]
exit /b 2

:fail
echo [IMDB] Training stopped. Inspect errors above and result\deep\run.log.
echo After fixing the error, rerun train_night.cmd. Existing checkpoints will be reused.
pause
exit /b 1

:report_error
echo [IMDB] Training completed. Report generation failed. Check errors above.
pause
exit /b 1
