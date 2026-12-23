param(
    [switch]$Offline,
    [switch]$FullMarket,
    [string]$AsOf = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$arguments = @("-X", "utf8", "-m", "quantlab", "pipeline")
if ($Offline) { $arguments += "--offline" }
if ($FullMarket) { $arguments += "--full-market" }
if ($AsOf) { $arguments += @("--as-of", $AsOf) }
& python @arguments
exit $LASTEXITCODE
