@echo off
setlocal
set "PSModulePath="
cd /d "%~dp0" || exit /b 1
title DinoYolo - Windows CPU
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1" -Cpu %*
if errorlevel 1 (
  echo DinoYolo failed. See the error above.
  pause
  exit /b 1
)
