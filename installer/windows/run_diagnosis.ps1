<#
.SYNOPSIS
Collect a GALLOP Windows runtime diagnostic report for support analysis.

.DESCRIPTION
Runs installer/windows/diagnose_runtime.py with the bundled Python runtime from
an installed GALLOP payload. It builds or reuses a separate env.diag directory
using the same install command as the installer, probes import torch and
gallop-ui.exe --help, walks PE import dependencies, and writes one text report.

This script does not run the installer, change GALLOP settings, or modify the
existing env directory. Package downloads use uv's normal cache and may take a
few minutes if env.diag does not already exist.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File .\run_diagnosis.ps1

.EXAMPLE
powershell -ExecutionPolicy Bypass -File .\run_diagnosis.ps1 -RuntimeProfile gpu-latest-cu132
#>
[CmdletBinding()]
param(
    [string]$AppDir = (Join-Path $env:LOCALAPPDATA "Programs\GALLOP"),
    [string]$RuntimeProfile = "auto",
    [string]$EnvDir = "",
    [string]$OutputPath = "",
    [string]$DiagnoseScript = "",
    [switch]$Recreate
)

$ErrorActionPreference = "Stop"

if (-not $OutputPath) {
    $desktop = [Environment]::GetFolderPath("Desktop")
    if ($desktop) {
        $OutputPath = Join-Path $desktop "gallop-runtime-diagnosis.txt"
    } else {
        $OutputPath = Join-Path (Get-Location) "gallop-runtime-diagnosis.txt"
    }
}
$OutputPath = [System.IO.Path]::GetFullPath($OutputPath)

if (-not (Test-Path -LiteralPath $AppDir -PathType Container)) {
    throw "GALLOP application directory not found: $AppDir. Run the Windows installer once first or pass -AppDir."
}
if (-not (Test-Path -LiteralPath (Join-Path $AppDir "python\python.exe") -PathType Leaf)) {
    throw "Bundled Python runtime not found under $AppDir\python. Run the Windows installer once first."
}
if (-not (Test-Path -LiteralPath (Join-Path $AppDir "uv.exe") -PathType Leaf)) {
    throw "Bundled uv.exe not found under $AppDir."
}

if (-not $DiagnoseScript) {
    $adjacent = Join-Path $PSScriptRoot "diagnose_runtime.py"
    $installed = Join-Path $AppDir "tools\diagnose_runtime.py"
    if (Test-Path -LiteralPath $adjacent -PathType Leaf) {
        $DiagnoseScript = $adjacent
    } elseif (Test-Path -LiteralPath $installed -PathType Leaf) {
        $DiagnoseScript = $installed
    } else {
        $cacheDir = Join-Path $env:TEMP "gallop-diagnose"
        New-Item -ItemType Directory -Path $cacheDir -Force | Out-Null
        $DiagnoseScript = Join-Path $cacheDir "diagnose_runtime.py"
        $url = "https://raw.githubusercontent.com/mspillman/gallop/development/installer/windows/diagnose_runtime.py"
        Write-Host "Downloading diagnostic script from $url"
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $DiagnoseScript
    }
}
$DiagnoseScript = [System.IO.Path]::GetFullPath($DiagnoseScript)
if (-not (Test-Path -LiteralPath $DiagnoseScript -PathType Leaf)) {
    throw "Diagnostic script not found: $DiagnoseScript"
}

$outputDir = Split-Path -Parent $OutputPath
if ($outputDir -and -not (Test-Path -LiteralPath $outputDir)) {
    New-Item -ItemType Directory -Path $outputDir -Force | Out-Null
}

$envDescription = if ($EnvDir) { $EnvDir } else { Join-Path $AppDir "env.diag" }
Write-Host "GALLOP runtime diagnosis"
Write-Host "  App directory:      $AppDir"
Write-Host "  Diagnostic env:     $envDescription"
Write-Host "  Profile:            $RuntimeProfile"
Write-Host "  Report:             $OutputPath"
Write-Host ""
Write-Host "This creates/reuses the diagnostic env without running the installer or"
Write-Host "changing your existing GALLOP environment. It may take several minutes if"
Write-Host "packages need to be downloaded into the diagnostic env."
Write-Host ""

$pythonArgs = @(
    $DiagnoseScript,
    "--app-dir", $AppDir,
    "--profile", $RuntimeProfile,
    "--output", $OutputPath
)
if ($EnvDir) {
    $pythonArgs += @("--env-dir", $EnvDir)
}
if ($Recreate) {
    $pythonArgs += "--recreate"
}

& (Join-Path $AppDir "python\python.exe") @pythonArgs
$exitCode = $LASTEXITCODE

if (Test-Path -LiteralPath $OutputPath -PathType Leaf) {
    Write-Host ""
    Write-Host "Report ready: $OutputPath"
    Write-Host "Please copy this file back for analysis."
} else {
    Write-Warning "Diagnostic report was not written to $OutputPath (exit code $exitCode)."
}
exit $exitCode
