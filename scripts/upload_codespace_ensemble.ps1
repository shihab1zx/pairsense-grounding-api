$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$bundle = Join-Path $repoRoot 'tmp\pairsense-ensemble.zip'
$weights = 'C:\Users\PC\Downloads\ens_plus_rl_weights.zip'
try {
    if (-not (Test-Path -LiteralPath $bundle)) { throw "Missing application bundle: $bundle" }
    if (-not (Test-Path -LiteralPath $weights)) { throw "Missing weights: $weights" }
    $spacesJson = & gh codespace list --repo shihab1zx/pairsense-grounding-api --json name,displayName,state
    if ($LASTEXITCODE -ne 0) { throw 'Could not list Codespaces.' }
    $spaces = @($spacesJson | ConvertFrom-Json)
    if ($spaces.Count -eq 0) { throw 'No Codespace found for this repository.' }
    if ($spaces.Count -eq 1) {
        $space = $spaces[0].name
    } else {
        $spaces | Format-Table name,displayName,state
        $space = Read-Host 'Enter the exact Codespace name'
        if ($space -notin $spaces.name) { throw 'Codespace name was not in the list.' }
    }
    Write-Host "Uploading to $space"
    & gh codespace cp -c $space $bundle 'remote:/home/codespace/pairsense-ensemble.zip'
    if ($LASTEXITCODE -ne 0) { throw 'Application upload failed.' }
    & gh codespace cp -c $space $weights 'remote:/home/codespace/ens_plus_rl_weights.zip'
    if ($LASTEXITCODE -ne 0) { throw 'Weights upload failed.' }
    $remoteCommand = 'python3 -m zipfile -e /home/codespace/pairsense-ensemble.zip /home/codespace/pairsense-ensemble && bash /home/codespace/pairsense-ensemble/deploy/codespaces/deploy_ensemble.sh'
    & gh codespace ssh -c $space -- $remoteCommand
    if ($LASTEXITCODE -ne 0) { throw 'Cloud deployment failed. See output above.' }
    Write-Host 'Deployment completed. Open the Codespace port 8000 to view the demo.'
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
}
