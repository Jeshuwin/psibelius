param(
    [ValidateSet("core", "dev", "neural", "openmm")]
    [string]$Profile = "core",
    [string]$Python = "python",
    [string]$Venv = ""
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $Venv) { $Venv = Join-Path $Root ".venv" }

& $Python -c 'import sys; assert sys.version_info >= (3, 10), "Psibelius requires Python 3.10+"'
& $Python -m venv $Venv
$VenvPython = Join-Path $Venv "Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip setuptools wheel

$Extra = switch ($Profile) {
    "core" { "" }
    "dev" { "[dev]" }
    "neural" { "[dev,neural]" }
    "openmm" { "[dev,openmm]" }
}
& $VenvPython -m pip install -e "$Root$Extra"
& $VenvPython (Join-Path $Root "scripts\psibelius_assets.py") --root $Root doctor

Write-Host ""
Write-Host "Psibelius core is installed in $Venv"
Write-Host "Activate it with:"
Write-Host "  $Venv\Scripts\Activate.ps1"
Write-Host "Install frozen runtime assets with:"
Write-Host "  python scripts\psibelius_assets.py fetch runtime"
