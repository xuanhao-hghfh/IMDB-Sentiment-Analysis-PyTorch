@echo off
setlocal
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "PYTHONUTF8=1"
if not defined NLP_PYTHON set "NLP_PYTHON=C:\Program Files\python\Python312\python.exe"
if not exist "%NLP_PYTHON%" set "NLP_PYTHON=python"
if /i "%~1"=="--smoke" goto smoke
if /i "%~1"=="--preview" goto preview
if not "%~1"=="" goto usage
echo [IMDB] Training 4 new seeds. Progress in result\extended\run.log.
"%NLP_PYTHON%" -B -u -X faulthandler src\extended.py --train
if not "%errorlevel%"=="0" goto fail
if exist "result\report\IMDB_extended.docx" goto success
"%NLP_PYTHON%" -B -u src\course_report.py --output result\report\IMDB_extended.docx
if not "%errorlevel%"=="0" goto report_error
:success
echo [IMDB] Completed. Check result\extended and result\report\IMDB_extended.docx.
echo No official test was run.
pause
exit /b 0
:smoke
"%NLP_PYTHON%" -B -u -X faulthandler src\extended.py --smoke
exit /b %errorlevel%
:preview
"%NLP_PYTHON%" -B -u -X faulthandler src\extended.py --preview
exit /b %errorlevel%
:usage
echo Usage: train_extended.cmd [--smoke or --preview]
exit /b 2
:fail
echo [IMDB] Check result\extended\run.log. Rerun train_extended.cmd after fixing the error.
pause
exit /b 1
:report_error
echo [IMDB] Training completed. Report failed. Check the error above.
pause
exit /b 1
