param(
    [Parameter(Mandatory = $true)]
    [string]$PythonDir,

    [Parameter(Mandatory = $true)]
    [string]$UvExe,

    [Parameter(Mandatory = $true)]
    [string]$WheelPath,

    [Parameter(Mandatory = $true)]
    [string]$PayloadDir
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $PythonDir -PathType Container)) {
    throw "Python directory not found: $PythonDir"
}
if (-not (Test-Path -LiteralPath $UvExe -PathType Leaf)) {
    throw "uv executable not found: $UvExe"
}
if (-not (Test-Path -LiteralPath $WheelPath -PathType Leaf)) {
    throw "GALLOP wheel not found: $WheelPath"
}

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$iconPath = Join-Path $scriptDir "gallop.ico"
if (-not (Test-Path -LiteralPath $iconPath -PathType Leaf)) {
    throw "GALLOP icon not found: $iconPath"
}
$resolvedPayload = [System.IO.Path]::GetFullPath($PayloadDir)
if (Test-Path -LiteralPath $resolvedPayload) {
    Remove-Item -LiteralPath $resolvedPayload -Recurse -Force
}
New-Item -ItemType Directory -Path $resolvedPayload | Out-Null
New-Item -ItemType Directory -Path (Join-Path $resolvedPayload "tools") | Out-Null
New-Item -ItemType Directory -Path (Join-Path $resolvedPayload "wheel") | Out-Null

Write-Host "Copying bundled Python runtime from $PythonDir"
Copy-Item -LiteralPath $PythonDir -Destination (Join-Path $resolvedPayload "python") -Recurse -Force
Copy-Item -LiteralPath $UvExe -Destination (Join-Path $resolvedPayload "uv.exe") -Force
Copy-Item -LiteralPath (Join-Path $scriptDir "detect_profile.py") -Destination (Join-Path $resolvedPayload "tools\detect_profile.py") -Force
Copy-Item -LiteralPath (Join-Path $scriptDir "setup_runtime.py") -Destination (Join-Path $resolvedPayload "tools\setup_runtime.py") -Force
Copy-Item -LiteralPath $iconPath -Destination (Join-Path $resolvedPayload "gallop.ico") -Force
Copy-Item -LiteralPath $WheelPath -Destination (Join-Path $resolvedPayload "wheel\$(Split-Path -Leaf $WheelPath)") -Force

$bundledPython = Join-Path $resolvedPayload "python\python.exe"
if (-not (Test-Path -LiteralPath $bundledPython -PathType Leaf)) {
    throw "Bundled python.exe missing at $bundledPython"
}
& $bundledPython -c "import sys, ctypes, json; print('bundled python', sys.version)"
if ($LASTEXITCODE -ne 0) {
    throw "Bundled Python smoke test failed"
}
& $bundledPython (Join-Path $resolvedPayload "tools\detect_profile.py") --format lines --output (Join-Path $env:TEMP "gallop-payload-detect.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Bundled detector smoke test failed"
}
Remove-Item -LiteralPath (Join-Path $env:TEMP "gallop-payload-detect.txt") -Force -ErrorAction SilentlyContinue

$sizeBytes = (Get-ChildItem -LiteralPath $resolvedPayload -Recurse -File | Measure-Object -Property Length -Sum).Sum
$sizeMb = [math]::Round($sizeBytes / 1MB, 1)
Write-Host "Payload prepared at $resolvedPayload ($sizeMb MiB)"
