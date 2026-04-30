@echo off
setlocal

set "SCRIPT_DIR=%~dp0"

echo === MZI Component Detector ===

echo.
echo [1/2] Setting up backend...
cd /d "%SCRIPT_DIR%server"

pip install -r requirements.txt >nul 2>&1

echo   Starting backend on :8000...
start "MZI Backend" /min cmd /c "cd /d \"%SCRIPT_DIR%server\" && python main.py"

echo [2/2] Setting up frontend...
cd /d "%SCRIPT_DIR%client"

if not exist node_modules (
    echo   Installing Node dependencies...
    call npm install
)

echo   Starting frontend on :5173...
echo.
echo Open http://localhost:5173 in your browser.
echo.
call npm run dev

endlocal
