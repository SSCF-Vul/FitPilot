# FitPilot 本地一键启动脚本（FastAPI + SSE + LangGraph + Web 前端）
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$pythonExe = if (Test-Path $venvPython) { $venvPython } else { "python" }

Write-Host "Starting FitPilot at http://127.0.0.1:8080 ..." -ForegroundColor Cyan
& $pythonExe -m uvicorn fitpilot_app.main:app --host 127.0.0.1 --port 8080
