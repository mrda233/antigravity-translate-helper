@echo off
setlocal EnableDelayedExpansion

set "PY_EXE="

rem 0. Explicit override via environment variable
if defined ANTIGRAVITY_PYTHON (
    if exist "%ANTIGRAVITY_PYTHON%" set "PY_EXE=%ANTIGRAVITY_PYTHON%"
)

rem 1. Common real Python distributions on Windows (skip Microsoft Store stub)
if not defined PY_EXE (
    for %%P in (
        "%USERPROFILE%\miniconda3\python.exe"
        "%USERPROFILE%\anaconda3\python.exe"
        "%USERPROFILE%\miniforge3\python.exe"
        "%USERPROFILE%\mambaforge\python.exe"
        "%LOCALAPPDATA%\miniconda3\python.exe"
        "%LOCALAPPDATA%\anaconda3\python.exe"
        "C:\ProgramData\miniconda3\python.exe"
        "C:\ProgramData\anaconda3\python.exe"
    ) do (
        if not defined PY_EXE if exist %%~P set "PY_EXE=%%~P"
    )
)

rem 2. Standard per-user Python.org installs (%LOCALAPPDATA%\Programs\Python\Python3*\python.exe)
if not defined PY_EXE if exist "%LOCALAPPDATA%\Programs\Python" (
    for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
        if exist "%%~fD\python.exe" set "PY_EXE=%%~fD\python.exe"
    )
)

rem 3. Scan PATH via where.exe, explicitly skipping WindowsApps stub
if not defined PY_EXE (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        echo %%~fP | findstr /i "\\WindowsApps\\" >nul
        if errorlevel 1 (
            if not defined PY_EXE if exist "%%~fP" set "PY_EXE=%%~fP"
        )
    )
)

rem 4. Execute resolved real Python 3 with UTF-8 mode
if defined PY_EXE (
    "%PY_EXE%" -X utf8 %*
    exit /b !ERRORLEVEL!
)

rem 5. Final fallback: Windows Python launcher (py -3)
where py >nul 2>&1
if not errorlevel 1 (
    py -3 -X utf8 %*
    exit /b !ERRORLEVEL!
)

echo [antigravity-translate-helper] Error: No real Python 3 interpreter found. 1>&2
exit /b 1
