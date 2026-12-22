@echo off
:: Windowless launcher. uvr-glow.vbs is the real entry point: it starts the
:: interpreter with no console at all, which is the whole point of this app.
cd /d "%~dp0"
start "" wscript.exe "%~dp0uvr-glow.vbs"
