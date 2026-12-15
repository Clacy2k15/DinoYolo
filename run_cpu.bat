@echo off
setlocal
set "PSModulePath="
cd /d "%~dp0"
set DINOYOLO_DEVICE=cpu
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1" -Cpu
if errorlevel 1 (
  pause
  exit /b 1
)
