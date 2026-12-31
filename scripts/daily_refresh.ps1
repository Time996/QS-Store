param(
    [string]$AsOf = "",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force -Path (Join-Path (Get-Location) "logs") | Out-Null

$py = "C:\Users\dell\AppData\Local\Programs\Python\Python312\python.exe"
if (-not (Test-Path -LiteralPath $py)) {
    $py = (Get-Command python -ErrorAction Stop).Source
}
$arguments = @("-X", "utf8", "-m", "quantlab.refresh", "run")
if ($AsOf) { $arguments += @("--as-of", $AsOf) }
if ($Force) { $arguments += "--force" }

& $py @arguments *>> (Join-Path (Get-Location) "logs\daily_refresh_console.log")
exit $LASTEXITCODE
