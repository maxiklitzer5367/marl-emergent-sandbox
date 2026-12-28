param(
    [string]$ProjectRoot = "C:\AI_Projekts",
    [switch]$ForceCpu,
    [switch]$SkipVerify
)

$ErrorActionPreference = "Stop"

Write-Host "=== MARL Sandbox Setup ===" -ForegroundColor Cyan
Set-Location -Path $ProjectRoot

$pythonCmd = $null
foreach ($candidate in @("py -3.12", "py -3.11", "py -3.10", "python", "python3")) {
    try {
        $parts = $candidate.Split(" ")
        if ($parts.Count -eq 2) {
            $ver = & $parts[0] $parts[1] --version 2>$null
        } else {
            $ver = & $parts[0] --version 2>$null
        }
        if ($LASTEXITCODE -eq 0 -and $ver -match "Python 3\.(1[0-9]|[2-9][0-9])") {
            $pythonCmd = $candidate
            Write-Host "Gefunden: $ver ($candidate)" -ForegroundColor Green
            break
        }
    } catch {
        continue
    }
}

if (-not $pythonCmd) {
    throw "Kein kompatibles Python 3.10+ gefunden. Bitte Python 3.11 oder 3.12 installieren."
}

$venvPath = Join-Path $ProjectRoot ".venv"
$venvPython = Join-Path $venvPath "Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "Erstelle virtuelle Umgebung in $venvPath ..." -ForegroundColor Yellow
    $parts = $pythonCmd.Split(" ")
    if ($parts.Count -eq 2) {
        & $parts[0] $parts[1] -m venv $venvPath
    } else {
        & $parts[0] -m venv $venvPath
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Erstellung der virtuellen Umgebung fehlgeschlagen."
    }
} else {
    Write-Host "Bestehende virtuelle Umgebung gefunden: $venvPath" -ForegroundColor Green
}

Write-Host "Aktualisiere pip, setuptools und wheel ..." -ForegroundColor Yellow
& $venvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) {
    throw "pip-Upgrade fehlgeschlagen."
}

$hasNvidia = $false
if (-not $ForceCpu) {
    try {
        $gpuOut = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null
        if ($LASTEXITCODE -eq 0 -and $gpuOut) {
            $hasNvidia = $true
            Write-Host "NVIDIA-GPU erkannt: $($gpuOut -join ', ')" -ForegroundColor Green
        }
    } catch {
        $hasNvidia = $false
    }
}

if ($hasNvidia) {
    Write-Host "Installiere PyTorch mit CUDA-Unterstuetzung (Fallback auf Standard-PyPI bei Fehler) ..." -ForegroundColor Yellow
    try {
        & $venvPython -m pip install torch --index-url https://download.pytorch.org/whl/cu124
        if ($LASTEXITCODE -ne 0) {
            throw "cu124 wheel nicht verfuegbar"
        }
    } catch {
        Write-Host "CUDA-12.4-Wheel nicht erreichbar, installiere Standard-PyTorch ..." -ForegroundColor DarkYellow
        & $venvPython -m pip install torch
        if ($LASTEXITCODE -ne 0) {
            throw "PyTorch-Installation fehlgeschlagen."
        }
    }
} else {
    Write-Host "Keine NVIDIA-GPU aktiv (oder -ForceCpu gesetzt). Installiere CPU-PyTorch ..." -ForegroundColor Yellow
    & $venvPython -m pip install torch
    if ($LASTEXITCODE -ne 0) {
        throw "PyTorch-Installation fehlgeschlagen."
    }
}

Write-Host "Installiere Projekt-Abhaengigkeiten aus requirements.txt ..." -ForegroundColor Yellow
& $venvPython -m pip install -r (Join-Path $ProjectRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Installation aus requirements.txt fehlgeschlagen."
}

if (-not $SkipVerify) {
    Write-Host "Pruefe installierte Kernpakete ..." -ForegroundColor Cyan
    $verifyCode = @"
import os, sys, numpy, scipy, torch, mujoco, chess, pydantic, fastapi, uvicorn, websockets, psutil
print('Python:', sys.version.split()[0])
print('CPU cores:', os.cpu_count())
print('NumPy:', numpy.__version__)
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
print('MuJoCo:', mujoco.__version__)
print('FastAPI:', fastapi.__version__)
print('Pydantic:', pydantic.__version__)
"@
    & $venvPython -c $verifyCode
    if ($LASTEXITCODE -ne 0) {
        throw "Paket-Verifikation fehlgeschlagen."
    }
}

Write-Host "=== Setup abgeschlossen! Starte spaeter mit .\start.ps1 ===" -ForegroundColor Green
