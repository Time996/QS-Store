param(
    [int]$Port = 8765,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$arguments = @("-X", "utf8", "-m", "quantlab", "serve", "--port", "$Port")
if ($NoBrowser) { $arguments += "--no-browser" }
& python @arguments
exit $LASTEXITCODE
