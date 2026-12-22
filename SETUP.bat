@echo off
title Setup
echo Setting this project up on this PC. Leave this window open.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
echo.
pause
