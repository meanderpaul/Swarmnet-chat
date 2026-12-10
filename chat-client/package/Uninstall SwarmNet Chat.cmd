@echo off
REM Removes SwarmNet Chat for this Windows user from this download.
setlocal
set "HERE=%~dp0"
if exist "%HERE%SwarmNetChat.exe" (
  "%HERE%SwarmNetChat.exe" --uninstall %*
  goto done
)
if exist "%HERE%python\python.exe" if exist "%HERE%chat_installer.py" (
  cd /d "%HERE%"
  "%HERE%python\python.exe" "%HERE%chat_installer.py" --uninstall %*
  goto done
)
echo SwarmNet Chat could not find its installer files in this folder.
echo Download SwarmNetChat.exe from the SwarmNet Chat releases page and run that file instead.
echo https://github.com/meanderpaul/Swarmnet-chat/releases/latest
:done
echo.
echo %* | findstr /C:"--yes" >nul || pause
