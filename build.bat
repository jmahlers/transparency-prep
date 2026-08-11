@echo off
REM Double-click this on Windows to build TransparencyPrep.exe.
REM It must sit in the same folder as build.py and transparency_prep.py.

cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
    set PY=py -3
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python is not installed, or is not on the PATH.
        echo Install it from https://www.python.org/downloads/windows/
        echo and tick "Add python.exe to PATH" during setup.
        echo.
        pause
        exit /b 1
    )
    set PY=python
)

echo Building TransparencyPrep.exe ...
echo.
%PY% build.py %*

echo.
if errorlevel 1 (
    echo Build failed. The messages above say why.
) else (
    echo Finished. The exe is in the dist folder.
)
pause
