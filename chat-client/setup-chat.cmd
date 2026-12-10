@echo off
REM ===== SwarmNet Chat setup (Windows) =====
REM Double-click to install or update.  Options: --no-gpu  --uninstall  (no invite code)
setlocal
cd /d "%~dp0"
if not exist "%~dp0..\swarmnet\swarmnet_core\installer.py" echo Keep this chat-client folder next to the swarmnet folder - extract the whole repo - then run setup-chat.cmd again. & pause & exit /b 1
set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul && set "PY=python"
if not defined PY echo Python 3.10 or newer wasn't found - installing Python 3.12 for your user with winget...
if not defined PY winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY echo Couldn't install Python automatically. Get it from python.org, tick "Add python.exe to PATH", then run setup-chat.cmd again. & pause & exit /b 1
%PY% "%~dp0chat_installer.py" %*
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%
