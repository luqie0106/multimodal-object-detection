#Requires -Version 7.0
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$path=Join-Path (Get-Location) 'run_mmd_r13_v08_windows.ps1'
$tokens=$null;$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($path,[ref]$tokens,[ref]$errors)
if($errors.Count){throw ("PowerShell parse errors:`n"+($errors|Out-String))}
$source=Get-Content $path -Raw
foreach($required in @(
 "ValidateSet('Start','Run','Status','Stop')",'AfterR12JobId','R10JobId',
 "TaskName MMD-R13-V08",'Local\MMD-R5A-GPU','r5a_windows_process.ps1',
 'r11_deim.py','--complete','--profile','L-1024-b2','r13_v08_submission.py',
 "'deim-check','preflight','collect','validate','pack','verify','audit','project','final'",
 '--v06-result','--rt-run','--rt-training-exit','--rt-cache','--test-zip','--deim-cache','--result-dir','--stop-file',
 'training_exit_path.txt','Get-R5AResourceHealth','Invoke-R5AChildProcess','stdout.log','stderr.log',
 'attempt-','Move-Item (Join-Path $job $name)','$plan.code_identity','source-identity')){
 if(!$source.Contains($required)){throw "Missing V08 launcher contract: $required"}
}
if($source -notmatch 'while\(!\(Test-Path "\$dependency/exit_code\.txt"\)\)'){throw 'R13 must wait for the R12 pipeline exit marker'}
if($source -notmatch "exit_code\.txt.*-Raw\)\.Trim\(\) -ne '0'"){throw 'R13 must reject unsuccessful R12 completion'}
if($source -notmatch 'if\(\$Resume\).*code_identity' -and $source -notmatch '\$plan\.code_identity -ne \$identity'){throw 'Missing source identity validation'}
if($source -match 'ExecutionTimeLimit.*FromMinutes|DeadlineUtc'){throw 'R13 must not impose a hard workload timeout'}
if($source -notmatch '\$stage -eq ''collect''\)\{\$python=\$deimPy'){throw 'DEIM native collection must run in the DEIM environment'}
'R13 V08 PowerShell parser and static contract checks passed; no task/GPU launched.'
