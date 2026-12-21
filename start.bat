@echo off
call conda activate ranking_env || exit /b 1
cd /d "%~dp0" || exit /b 1
code .
