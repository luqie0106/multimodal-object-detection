#Requires -Version 7.0
$ErrorActionPreference = 'Stop'
$path = Join-Path $PSScriptRoot '..\run_mmd_r10_rtdetr_windows.ps1'
$tokens = $null
$errors = $null
[System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path $path),[ref]$tokens,[ref]$errors) | Out-Null
if ($errors.Count) { throw ($errors | ForEach-Object { $_.Message } | Out-String) }
$source = Get-Content -LiteralPath $path -Raw
$required = @(
    "'Smoke','Train','Status','Stop','Run'",
    "'Local\MMD-R5A-GPU'",
    'Invoke-R5AChildProcess',
    'ExecutionTimeLimit ([TimeSpan]::Zero)',
    "'rtdetr_smoke_success.json'",
    "'--interrupt-after-epoch','1'",
    "'--interrupt-after-epoch','2'",
    "'--resume'",
    'telemetry.csv',
    'exit_code.txt'
)
foreach ($text in $required) {
    if (!$source.Contains($text)) { throw "R10 Windows launcher is missing required lifecycle behavior: $text" }
}
Write-Output 'R10 Windows launcher syntax and lifecycle assertions passed.'
