# Run the staff detector on one video.
# Usage: powershell -ExecutionPolicy Bypass -File .\run_demo.ps1 -Video "D:\path\video.mp4" [-Out outputs]
param(
    [Parameter(Mandatory = $true)][string]$Video,
    [string]$Device = "",
    [string]$Out = "outputs"
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath $Video)) { throw "Video not found: $Video" }

$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $vpy)) { throw ".venv not found. See README.md (Setup)." }

$cmdArgs = @("scripts\detect_staff.py", "--video", $Video, "--profile", "gpu", "--out", $Out)
if ($Device) { $cmdArgs += @("--device", $Device) }

$t0 = Get-Date
& $vpy @cmdArgs
if ($LASTEXITCODE -ne 0) { throw "detect_staff.py failed (exit $LASTEXITCODE)." }
$secs = ((Get-Date) - $t0).TotalSeconds
$stem = [System.IO.Path]::GetFileNameWithoutExtension($Video)
Write-Host ("Done in {0:N1} s (including model load). Outputs: {1}\{2}_{3}" -f $secs, $Out, $stem, "gpu")
