@echo off
REM Installs SwarmNet Chat for this Windows user from this download.
cd /d "%~dp0"
"%~dp0python\python.exe" "%~dp0chat_installer.py" %*
echo.
pause
