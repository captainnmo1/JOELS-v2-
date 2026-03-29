@echo off
title JOELS v2.0 - Startup
color 00

echo.
echo  ============================================================
echo   J O E L S  v2.0
echo   Joint Operations Economics Logistics System
echo  ============================================================
echo.

:: ── CONFIGURATION ────────────────────────────────────────────
set PROJECT=%~dp0
set JOELS_HTML=%PROJECT%dashboard\joels.html
set PORT=8001
:: ─────────────────────────────────────────────────────────────

:: Check project exists
if not exist "%PROJECT%api\main.py" (
    echo  [ERROR] Cannot find project at:
    echo          %PROJECT%
    echo.
    pause
    exit /b 1
)

:: Check venv exists
if not exist "%PROJECT%venv\Scripts\python.exe" (
    echo  [ERROR] Virtual environment not found.
    echo.
    pause
    exit /b 1
)

:: Check joels.html exists
if not exist "%JOELS_HTML%" (
    echo  [ERROR] joels.html not found at:
    echo          %JOELS_HTML%
    echo.
    pause
    exit /b 1
)

echo  [1/3] Starting JOELS API on port %PORT%...
echo.

:: Kill anything already on JOELS port
for /f "tokens=5" %%a in ('netstat -aon ^| find ":%PORT%" ^| find "LISTENING" 2^>nul') do (
    taskkill /f /pid %%a >nul 2>&1
)

:: Start API
start "JOELS_API" /min cmd /c "cd /d "%PROJECT%" && venv\Scripts\python.exe -m uvicorn api.main:app --port %PORT%"

:: Wait for API to boot
echo  [2/3] Waiting for API...
timeout /t 5 /nobreak >nul

echo  [3/3] Opening JOELS...
echo.

:: Open joels.html directly
start "" "%JOELS_HTML%"

echo  ============================================================
echo   JOELS is open in your browser.
echo   API running at: http://127.0.0.1:%PORT%
echo.
echo   Press any key to STOP the JOELS API and close.
echo  ============================================================
echo.
pause >nul

:: Clean shutdown
echo  Stopping JOELS API...
taskkill /f /fi "WINDOWTITLE eq JOELS_API" >nul 2>&1
taskkill /f /im uvicorn.exe >nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| find ":%PORT%" ^| find "LISTENING" 2^>nul') do (
    taskkill /f /pid %%a >nul 2>&1
)

echo  JOELS stopped. Goodbye.
timeout /t 2 /nobreak >nul
