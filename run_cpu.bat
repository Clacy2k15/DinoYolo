@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title DinoYolo - Windows CPU
set "DINOYOLO_DEVICE=cpu"
if not exist "offline.json" goto source
if not exist "DinoYolo-models\python\python.exe" goto missing
if not exist "offline.py" goto missing
"DinoYolo-models\python\python.exe" -I -B -u -X utf8 offline.py --cpu %*
if errorlevel 1 goto failed
exit /b 0

:source
if exist "DinoYolo-models\payload" goto missing
echo This is the source package. Online setup requires internet.
echo For offline use, download DinoYolo-Windows.zip from GitHub Releases.
set "PSModulePath="
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1" -Cpu %*
if errorlevel 1 goto failed
exit /b 0

:missing
echo Incomplete installation. Extract the entire DinoYolo-Windows.zip first.
:failed
echo Startup failed. See the details above.
pause
exit /b 1
