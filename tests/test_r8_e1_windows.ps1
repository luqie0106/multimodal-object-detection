# Exercise the launcher's real path helper without starting a workload.
$ErrorActionPreference = 'Stop'
$source = Get-Content -Raw (Join-Path $PSScriptRoot '..\run_mmd_r8_e1_windows.ps1')
$match = [regex]::Match($source, '(?ms)^function Get-TrainAttemptLogPath\([^\n]*\) \{.*?^\}')
if (!$match.Success) { throw 'Train log path helper is missing.' }
Invoke-Expression $match.Value
$root = Join-Path ([IO.Path]::GetTempPath()) 'r8-e1-path-test'
$r0first = Get-TrainAttemptLogPath $root 'R0-full' 1
$r0retry = Get-TrainAttemptLogPath $root 'R0-full' 2
$b2first = Get-TrainAttemptLogPath $root 'B2Long-full' 1
if ($r0first -eq $b2first -or $r0first -eq $r0retry -or $b2first -eq $r0retry) {
    throw 'Candidate or attempt log directories collide.'
}
Write-Output 'R8 E1 candidate and attempt log paths are isolated.'
