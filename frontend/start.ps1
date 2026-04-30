# MZI Detector — start backend + frontend
$ErrorActionPreference = "Stop"
$scriptDir = $PSScriptRoot

Write-Host "=== MZI Component Detector ===" -ForegroundColor Cyan

# --- Backend ---
Write-Host "`n[1/2] Setting up backend..." -ForegroundColor Yellow
$serverDir = Join-Path $scriptDir "server"

Push-Location $serverDir
try {
    if (-not (Test-Path "node_modules_marker" -ErrorAction SilentlyContinue)) {
        Write-Host "  Installing Python dependencies..."
        pip install -r requirements.txt
    }

    Write-Host "  Starting backend on :8000..."
    $backendJob = Start-Job -ScriptBlock {
        param($dir)
        Set-Location $dir
        python main.py
    } -ArgumentList $serverDir
} finally {
    Pop-Location
}

# --- Frontend ---
Write-Host "[2/2] Setting up frontend..." -ForegroundColor Yellow
$clientDir = Join-Path $scriptDir "client"

Push-Location $clientDir
try {
    if (-not (Test-Path "node_modules")) {
        Write-Host "  Installing Node dependencies..."
        npm install
    }

    Write-Host "  Starting frontend on :5173..."
    Write-Host "`nOpen http://localhost:5173 in your browser.`n" -ForegroundColor Green
    npm run dev
} finally {
    Pop-Location
    # Clean up backend when frontend exits
    if ($backendJob) {
        Stop-Job $backendJob -ErrorAction SilentlyContinue
        Remove-Job $backendJob -ErrorAction SilentlyContinue
    }
}
