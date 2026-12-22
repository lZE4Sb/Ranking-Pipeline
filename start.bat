@echo off
if defined RANKING_CONDA_ACTIVATE (
    call "%RANKING_CONDA_ACTIVATE%" ranking_env || exit /b 1
) else (
    call conda activate ranking_env || exit /b 1
)
cd /d "%~dp0" || exit /b 1
code .
