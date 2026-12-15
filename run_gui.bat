@echo off
setlocal
set "PSModulePath="
cd /d "%~dp0"
title DinoYolo - Windows
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1"
if errorlevel 1 (
  echo.
  echo Setup or inference failed. Keep this window open for details.
  pause
  exit /b 1
)
