@echo off
setlocal
pushd "%~dp0"
wsl.exe --cd "%CD%" bash ./start_studio.sh
if errorlevel 1 pause
popd
