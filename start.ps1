param(
    [string]$ProjectRoot = "C:\AI_Projekts",
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$NoBrowser,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
Set-Location -Path $ProjectRoot

$venvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "Virtuelle Umgebung fehlt ($venvPython). Bitte zuerst .\setup.ps1 ausfuehren."
}

$serverFile = Join-Path $ProjectRoot "server\app.py"
if (-not (Test-Path $serverFile)) {
    throw "server\app.py noch nicht vorhanden. Bitte zuerst alle Projektteile (A bis F) anlegen."
}

$env:PYTHONUNBUFFERED = "1"
$env:PYTHONPATH = $ProjectRoot

$url = "http://${BindHost}:${Port}"
Write-Host "Starte MARL Sandbox Server auf $url ..." -ForegroundColor Cyan

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($targetUrl)
        Start-Sleep -Seconds 2
        Start-Process $targetUrl
    } -ArgumentList $url | Out-Null
}

$uvicornArgs = @("-m", "uvicorn", "server.app:app", "--host", $BindHost, "--port", "$Port")
if ($Reload) {
    $uvicornArgs += "--reload"
}

& $venvPython @uvicornArgs
