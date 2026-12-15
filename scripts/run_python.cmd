@echo off
setlocal enabledelayedexpansion

if defined ANTIGRAVITY_PYTHON (
    if exist "%ANTIGRAVITY_PYTHON%" (
        "%ANTIGRAVITY_PYTHON%" %*
        exit /b %ERRORLEVEL%
    )
)

for /f "delims=" %%P in ('where python 2^>nul') do (
    echo %%P | findstr /i "WindowsApps" >nul
    if errorlevel 1 (
        if exist "%%P" (
            "%%P" %*
            exit /b %ERRORLEVEL%
        )
    )
)

for %%D in (
    "%USERPROFILE%\miniconda3\python.exe"
    "%USERPROFILE%\anaconda3\python.exe"
    "%LOCALAPPDATA%\miniconda3\python.exe"
    "%LOCALAPPDATA%\anaconda3\python.exe"
    "C:\ProgramData\miniconda3\python.exe"
    "C:\ProgramData\anaconda3\python.exe"
) do (
    if exist %%D (
        %%D %*
        exit /b %ERRORLEVEL%
    )
)

where py >nul 2>&1
if not errorlevel 1 (
    py -3 %*
    exit /b %ERRORLEVEL%
)

echo [antigravity-translate-helper] Error: No usable Python 3 interpreter found. 1>&2
exit /b 1
