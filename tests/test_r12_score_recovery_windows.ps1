#Requires -Version 7.0
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
foreach($file in @('run_mmd_r12_export_recovery_windows.ps1','run_mmd_r12_score_recovery_windows.ps1','run_mmd_r13_v08_windows.ps1')){
 $tokens=$null;$errors=$null
 [void][Management.Automation.Language.Parser]::ParseFile((Join-Path (Get-Location) $file),[ref]$tokens,[ref]$errors)
 if($errors.Count){throw "PowerShell parse errors in ${file}: $($errors|Out-String)"}
}
$source=Get-Content 'run_mmd_r12_score_recovery_windows.ps1' -Raw
foreach($required in @('$job/logs/$label','$job/rf-score','$job/joint-score','$job/best-score',
 'r12_rf_verify_candidates.py','Local\MMD-R5A-GPU','after_v08_job_id','Invoke-R5AChildProcess')){
 if(!$source.Contains($required)){throw "Missing recovery contract: $required"}
}
if($source -notmatch 'while\(!\(Test-Path "\$v08/exit_code\.txt"\)\)'){throw 'Best must wait for V08 exit'}
if((Get-Content 'run_mmd_r12_export_recovery_windows.ps1' -Raw) -notmatch '\$base/logs/\$label'){throw 'R12 stage logs must be distinct from outputs'}
'R12 score recovery launcher parsing/contracts passed.'
