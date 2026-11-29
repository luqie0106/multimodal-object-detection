#Requires -Version 7.0
param([Parameter(Mandatory)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$repo=(Get-Location).Path
if(Test-Path $Output){throw 'Use a fresh entry regression output'}
New-Item -ItemType Directory $Output | Out-Null
$sourceHash=(Get-FileHash run_mmd_r18_windows.ps1 -Algorithm SHA256).Hash
# Run the entire byte-identical launcher as a script in separate pwsh processes.
# Only its external dependencies/task APIs are test doubles in an isolated tree.
# No true approval, real scheduled task, Python workload or GPU query is created.
$helper=@'
function Save-EntryObservation([string]$at){
 $path=Get-Variable Approval -Scope Script -ValueOnly
 $policy=Get-Variable approvalRecord -Scope Script -ValueOnly
 if($path -isnot [string] -or $path -ne 'fixture.json'){throw 'Approval path parameter was changed'}
 if($policy -isnot [pscustomobject]){throw 'Decoded policy is not PSCustomObject'}
 if(($policy.operations -join ',') -ne 'cascade_smoke,cascade_train,c2_smoke,c2_train'){throw 'Operations lost'}
 if($policy.allow_known_archive_recovery -ne $true){throw 'Script-scope recovery policy lost'}
 @{at=$at;path_type=$path.GetType().FullName;path=$path;record_type=$policy.GetType().FullName;operations=$policy.operations;recovery=$policy.allow_known_archive_recovery} |
  ConvertTo-Json -Compress | Add-Content "$PSScriptRoot/observations.jsonl"
}
function Invoke-R5AChildProcess {
 param($PythonPath,$PythonArgs,$WorkingDirectory,$StdoutPath,$StderrPath,$PollSeconds)
 New-Item -ItemType Directory (Split-Path $StdoutPath -Parent) -Force | Out-Null
 Set-Content $StdoutPath 'Isolated entry regression; workload not executed'
 Set-Content $StderrPath ''
 if($PythonArgs[0] -eq 'r18_control.py'){
  if($PythonArgs[3] -ne 'fixture.json'){throw 'Approval checker received a corrupted path'}
  return [pscustomobject]@{Code=$(if(Test-Path "$PSScriptRoot/reject.fixture"){1}else{0});CleanupOk=$true}
 }
 if($PythonArgs[0] -ne 'r18_handoff.py'){throw 'Entry regression must never reach a GPU stage'}
 Save-EntryObservation 'handoff'
 if('--allow-recovery' -notin $PythonArgs){throw 'Classify lost script-scope recovery permission'}
 $dest=$PythonArgs[[Array]::IndexOf($PythonArgs,'--output')+1]
 @{classification='A';action='wait';accepted=$false} | ConvertTo-Json | Set-Content $dest
 return [pscustomobject]@{Code=0;CleanupOk=$true}
}
function Get-CimInstance {return @()}
function Get-ScheduledTask {param($TaskName) if($TaskName -eq 'MMD-R15-Queue'){return @{State='Running'}}}
function New-ScheduledTaskAction {param($Execute,$Argument,$WorkingDirectory) return @{Execute=$Execute;Arguments=$Argument;WorkingDirectory=$WorkingDirectory}}
function New-ScheduledTaskPrincipal {param($UserId,$LogonType,$RunLevel) return @{UserId=$UserId;LogonType=$LogonType;RunLevel=$RunLevel}}
function New-ScheduledTaskSettingsSet {param($ExecutionTimeLimit,$MultipleInstances,[switch]$AllowStartIfOnBatteries,[switch]$DontStopIfGoingOnBatteries) return @{ExecutionTimeLimit=$ExecutionTimeLimit;MultipleInstances=$MultipleInstances}}
function Register-ScheduledTask {
 param($TaskName,$Action,$Principal,$Settings,[switch]$Force)
 Save-EntryObservation 'register'
 if($Action.Arguments -notmatch '-Approval "fixture.json"'){throw 'Scheduled Run lost external Approval argument'}
 @{task=$TaskName;action=$Action;principal=$Principal} | ConvertTo-Json -Depth 5 | Set-Content "$PSScriptRoot/registered.fixture.json"
}
function Start-ScheduledTask {param($TaskName) Save-EntryObservation 'start';Set-Content "$PSScriptRoot/started.fixture.txt" $TaskName}
function Start-Sleep {
 param($Seconds)
 if($Seconds -ne 300){throw 'Unexpected sleep/transition'}
 $j=Get-Variable job -Scope Script -ValueOnly
 $s=Get-Content "$j/status.json" -Raw | ConvertFrom-Json
 if($s.state -ne 'waiting' -or $s.detail -ne 'A: wait'){throw 'Run did not enter A/wait'}
 Copy-Item "$j/status.json" "$PSScriptRoot/observed-wait.json"
 Set-Content "$j/stop.requested" 'entry regression ends via existing cooperative stop'
}
'@
$gpu=@'
function Get-R18BlockingGpuProcesses {Save-EntryObservation 'gpu-query';return @()}
'@
$results=@()
foreach($case in @('Register','Start','Run','Recover','Denied')){
 $sandbox=Join-Path (Resolve-Path $Output) $case;New-Item -ItemType Directory $sandbox | Out-Null
 Copy-Item run_mmd_r18_windows.ps1 "$sandbox/run_mmd_r18_windows.ps1"
 if((Get-FileHash "$sandbox/run_mmd_r18_windows.ps1" -Algorithm SHA256).Hash -ne $sourceHash){throw 'Launcher copy differs'}
 Set-Content "$sandbox/r5a_windows_process.ps1" $helper
 Set-Content "$sandbox/r18_windows_gpu.ps1" $gpu
 @{approved=$false;operations=@('cascade_smoke','cascade_train','c2_smoke','c2_train');allow_known_archive_recovery=$true;note='Non-authorizing isolated test fixture'} | ConvertTo-Json | Set-Content "$sandbox/fixture.json"
 $mode=if($case -eq 'Denied'){'Start'}else{$case}
 if($case -eq 'Denied'){Set-Content "$sandbox/reject.fixture" 'external approval checker fails'}
 $p=Start-Process pwsh -ArgumentList @('-NoProfile','-File',"`"$sandbox/run_mmd_r18_windows.ps1`"",'-Mode',$mode,'-JobId','entry-fixture','-Approval','fixture.json') -WorkingDirectory $sandbox -PassThru -Wait -NoNewWindow -RedirectStandardOutput "$sandbox/stdout.log" -RedirectStandardError "$sandbox/stderr.log"
 Set-Content "$sandbox/exit_code.txt" $p.ExitCode
 $expected=if($case -in @('Run','Denied')){1}else{0}
 if($p.ExitCode -ne $expected){throw "Entry case $case failed; inspect $sandbox"}
 $registered=Test-Path "$sandbox/registered.fixture.json";$started=Test-Path "$sandbox/started.fixture.txt"
 if($registered -ne ($case -in @('Register','Start')) -or $started -ne ($case -eq 'Start')){throw "Unexpected task-double calls: $case"}
 if($case -eq 'Run' -and !(Test-Path "$sandbox/observed-wait.json")){throw 'Run entry did not reach wait'}
 if($case -ne 'Denied' -and !(Test-Path "$sandbox/observations.jsonl")){throw 'Missing entry type/scope observations'}
 $results+=@{case=$case;exit_code=$p.ExitCode;passed=$true;registered_test_double=$registered;started_test_double=$started}
}
@{passed=$true;cases=$results;launcher_sha256=$sourceHash.ToLower();
 scope='Entire byte-identical launcher entry in separate pwsh, external dependency test doubles; no real task/GPU/true approval';
 actual_registration=$false;cuda_executed=$false} | ConvertTo-Json -Depth 8 | Set-Content "$Output/result.json"
"R18 entry regression passed: $($results.Count) cases; logs: $Output; final exit code: 0"
