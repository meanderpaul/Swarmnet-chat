@echo off
REM Removes SwarmNet Chat from this PC.
cd /d "%~dp0"
"%~dp0python\python.exe" "%~dp0chat_installer.py" --uninstall %*
echo.
pause
