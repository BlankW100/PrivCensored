@echo off
rem Sets up PrivCensored on the first run, then starts it.
cd /d "%~dp0"
if not exist ".venv\ready" goto setup
fc /b requirements.txt ".venv\ready" >nul 2>nul && goto start
echo This version needs new libraries. Downloading them once...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
    echo That did not work, so PrivCensored starts without them. It will try again next time.
    timeout /t 5 >nul
    goto start
)
copy /y requirements.txt ".venv\ready" >nul
goto start
:setup
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
%PY% -c "import sys; sys.exit(sys.version_info < (3, 12))" 2>nul
if errorlevel 1 (
    echo PrivCensored needs Python 3.12 or newer. Get it from https://www.python.org/downloads/
    echo Tick "Add python.exe to PATH" in the installer, then run this file again.
    pause
    exit /b 1
)
echo First run: downloading what PrivCensored needs. This happens once.
%PY% -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto failed
copy /y requirements.txt ".venv\ready" >nul
:start
rem No console window: clicking inside one would pause the program.
start "" ".venv\Scripts\pythonw.exe" -m privcensored %*
exit /b
:failed
echo Setup did not finish. Check your internet connection and run this file again.
pause
exit /b 1
