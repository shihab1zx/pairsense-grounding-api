param(
    [string]$BaseUrl = "http://127.0.0.1:8000",
    [string]$AdminToken = "demo-admin",
    [string]$ApiKey = "",
    [string]$MetricsToken = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Push-Location $root
try {
    $demoArgs = @("scripts/demo.py", "--base-url", $BaseUrl, "--admin-token", $AdminToken)
    if ($ApiKey) { $demoArgs += @("--api-key", $ApiKey) }
    if ($MetricsToken) { $demoArgs += @("--metrics-token", $MetricsToken) }
    & python @demoArgs
} finally {
    Pop-Location
}
