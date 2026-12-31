$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$script = Join-Path $root "scripts\daily_refresh.ps1"
$action = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$script`""

Write-Host "Registering QuantLab scheduled refresh..."
schtasks /Create /TN "QuantLab Daily Refresh" /TR $action /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 17:30 /F
if ($LASTEXITCODE -ne 0) { throw "failed to register after-close task" }
schtasks /Create /TN "QuantLab Morning Catchup" /TR $action /SC DAILY /ST 08:30 /F
if ($LASTEXITCODE -ne 0) { throw "failed to register morning catch-up task" }
schtasks /Query /TN "QuantLab Daily Refresh"
schtasks /Query /TN "QuantLab Morning Catchup"
Write-Host "Done. Logs: $root\logs\daily_refresh.log ; console: $root\logs\daily_refresh_console.log"
