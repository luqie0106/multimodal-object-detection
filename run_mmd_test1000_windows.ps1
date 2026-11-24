param(
    [Parameter(Mandatory)] [ValidateSet('Preflight', 'Launch', 'Run', 'Status')] [string] $Mode,
    [ValidateSet('baseline', 'best', 'lowcost')] [string] $Recipe = 'best'
)

& (Join-Path $PSScriptRoot 'run_mmd_r4b_windows.ps1') -Mode $Mode -Scope test -TestRecipe $Recipe
exit $LASTEXITCODE
