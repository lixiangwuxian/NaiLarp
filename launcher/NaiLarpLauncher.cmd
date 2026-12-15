@echo off
setlocal
set "SCRIPT=%~dp0NaiLarpLauncher.ps1"
if not exist "%SCRIPT%" (
    echo [NaiLarp] Missing launcher script: "%SCRIPT%"
    pause
    exit /b 1
)
if "%~1"=="" (
    start "" powershell.exe -NoProfile -ExecutionPolicy Bypass -STA -WindowStyle Hidden -File "%SCRIPT%"
) else (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -STA -File "%SCRIPT%" %*
)
exit /b %errorlevel%
