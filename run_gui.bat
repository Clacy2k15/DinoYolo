@echo off
setlocal
cd /d "%~dp0" || goto :bad_directory

set "PY_EXE=%~dp0.venv-infer\Scripts\python.exe"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1" -PrepareGui
set "GUI_EXIT=%ERRORLEVEL%"
if not "%GUI_EXIT%"=="0" goto :failed

echo [Dinoyolo] Starting the local Streamlit app...
"%PY_EXE%" -m streamlit run "%~dp0dinoyolo_app\gui.py" --server.address=127.0.0.1 --server.headless=false --theme.base=light --theme.primaryColor="#1B59F8" --theme.backgroundColor="#F9F9FB" --theme.secondaryBackgroundColor="#FFFFFF" --theme.textColor="#111827" %*
set "GUI_EXIT=%ERRORLEVEL%"
if "%GUI_EXIT%"=="0" exit /b 0

:failed
echo [Dinoyolo] Launcher exited with code %GUI_EXIT%. See the error above.
pause
exit /b %GUI_EXIT%

:bad_directory
echo [Dinoyolo] Could not open the project directory "%~dp0".
pause
exit /b 1
