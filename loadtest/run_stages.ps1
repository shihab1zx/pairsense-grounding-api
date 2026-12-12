<#
.SYNOPSIS
  Stepped load test runner (Windows / PowerShell).

.DESCRIPTION
  Runs one Locust process per concurrency stage so every stage gets its own raw
  CSV. This is intentionally simple and auditable: the evidence directory holds
  the untouched Locust output for each step.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\loadtest\run_stages.ps1 `
      -Tag capacity -Users 10,25,50,100,200,400 -Duration 40
#>

param(
    [string]$Tag = "capacity",
    # Accepts "10,25,50" (also works when invoked with -File, where the whole
    # list arrives as one string instead of an int array).
    [string]$Users = "10,25,50,100,200,400",
    [int]$Duration = 40,
    [string]$HostUrl = "http://127.0.0.1:8000",
    [string]$Evidence = "",
    [switch]$ExpectFallback
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root
if (-not $Evidence) { $Evidence = Join-Path $root "evidence\loadtest" }
New-Item -ItemType Directory -Force -Path $Evidence | Out-Null
if ($ExpectFallback) { $env:EXPECT_FALLBACK = "1" } else { $env:EXPECT_FALLBACK = "0" }

$userList = @($Users -split '[,\s]+' | Where-Object { $_ } | ForEach-Object { [int]$_ })
foreach ($u in $userList) {
    $spawn = [Math]::Max(1, [Math]::Ceiling($u / 10))
    $prefix = Join-Path $Evidence "${Tag}_u$u"
    Write-Host "=== ${Tag}: $u users (spawn $spawn/s, ${Duration}s) ===" -ForegroundColor Cyan
    locust -f loadtest/locustfile.py --headless --host $HostUrl `
        --users $u --spawn-rate $spawn --run-time "${Duration}s" `
        --csv $prefix --csv-full-history --only-summary --exit-code-on-error 0
    if ($LASTEXITCODE -ne 0) { Write-Warning "locust exited with $LASTEXITCODE for $u users" }
}
Write-Host "raw evidence: $Evidence" -ForegroundColor Green
