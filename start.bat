@echo off
rem Start YouTube Video to Transcript (Windows). Double-click this file.
setlocal EnableExtensions
cd /d "%~dp0"

rem --- Microsoft Visual C++ Runtime (needed by the Whisper engine)
if not exist "%SystemRoot%\System32\msvcp140.dll" (
  echo The Microsoft Visual C++ Runtime is not installed. Install it first:
  echo   https://aka.ms/vs/17/release/vc_redist.x64.exe
  echo or run:  winget install Microsoft.VCRedist.2015+.x64
  echo Then start this app again.
  goto :fail
)

rem --- NVIDIA GPU
set "USE_GPU=0"
nvidia-smi >nul 2>&1 && set "USE_GPU=1"

rem --- Python virtual environment
if exist ".venv\Scripts\python.exe" goto :deps
set "PY="
rem Python 3.15+ is not supported yet: some pinned packages have no builds for it.
for %%V in (3.13 3.12 3.14 3.11 3.10) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 14))" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo Python 3.10 to 3.14 is required ^(3.13 recommended^).
  echo Download it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  goto :fail
)
echo First run: creating a virtual environment with %PY%...
%PY% -m venv .venv
if errorlevel 1 (
  rmdir /s /q .venv 2>nul
  echo Could not create the virtual environment.
  goto :fail
)

:deps
rem --- Dependencies (re-installed whenever the requirement files change)
copy /y requirements.txt ".venv\wanted-requirements.txt" >nul
if "%USE_GPU%"=="1" type requirements-gpu.txt >> ".venv\wanted-requirements.txt"
fc /b ".venv\wanted-requirements.txt" ".venv\installed-requirements.txt" >nul 2>&1
if not errorlevel 1 goto :run
echo Installing dependencies (the first time this takes a few minutes)...
".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
".venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt
if errorlevel 1 goto :fail
if "%USE_GPU%"=="1" (
  echo Installing NVIDIA GPU support...
  ".venv\Scripts\python.exe" -m pip install --quiet -r requirements-gpu.txt
  if errorlevel 1 goto :fail
)
copy /y ".venv\wanted-requirements.txt" ".venv\installed-requirements.txt" >nul

:run
".venv\Scripts\python.exe" app.py %*
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
pause
exit /b 1
