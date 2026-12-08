#Requires -Version 7.0
# Standalone C2-A1024 launcher: the already-built C2 chain of run_mmd_r18_windows.ps1, without the Cascade stages.
# Cascade (r18-night-01) stays safely paused; nothing of it is touched. Same approval, same handoff, same GPU mutex.
param(
 [Parameter(Mandatory)][ValidateSet('Start','Run','Status','Stop')][string]$Mode,
 [ValidatePattern('^[A-Za-z0-9_.-]+$')][string]$JobId='r18-c2a-01',
 [string]$Approval='runs/ops/r18-approved-rev2.json',
 [string]$Handoff='runs/ops/r18-jobs/r18-night-01/handoff-accepted.json',
 [switch]$Resume
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$repo=$PSScriptRoot;$job="runs/ops/r18-jobs/$JobId";$up='runs/val/mmd-r15-jobs/job-20261129-003315'
$task="MMD-R18-C2A-$JobId";$py="$repo/.r18-envs/cascade/Scripts/python.exe"
$fusion='C:/Users/96451/.conda/envs/fusion/python.exe';$deim="$repo/.r11-envs/deim/Scripts/python.exe"
if($Mode -eq 'Status'){
 Get-Content "$job/status.json" -ErrorAction SilentlyContinue
 if(Test-Path "$job/exit_code.txt"){"Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())"}
 "Logs: $job/logs";exit 0
}
if($Mode -eq 'Stop'){
 if(!(Test-Path $job)){throw 'Unknown C2-A job'}
 Set-Content "$job/stop.requested" ([DateTime]::UtcNow.ToString('o'))
 "C2-A cooperative stop requested: $JobId; training stops at the next epoch boundary";exit 0
}
. "$repo/r5a_windows_process.ps1"
. "$repo/r18_windows_gpu.ps1"
function State([string]$state,[string]$stage,[string]$detail=''){
 @{state=$state;stage=$stage;detail=$detail;utc=[DateTime]::UtcNow.ToString('o');job=$JobId} | ConvertTo-Json | Set-Content "$job/status.json"
}
function ApprovalCheck([string]$operation){
 $dir="$job/logs/authorization-$(Get-Date -Format yyyyMMdd-HHmmssfff)";New-Item -ItemType Directory $dir -Force | Out-Null
 $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs @('r18_control.py','check','--approval',$Approval,'--operation',$operation) -WorkingDirectory $repo -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log"
 Set-Content "$dir/exit_code.txt" $r.Code
 if($r.Code -ne 0 -or !$r.CleanupOk){throw "R18 approval or frozen identity failed for $operation"}
}
function Test-NoOtherGpuWork {
 if((Get-ScheduledTask -TaskName 'MMD-R18-r18-night-01').State -in @('Running','Queued')){throw 'Cascade R18 task is active'}
 if((Get-ScheduledTask -TaskName 'MMD-R20-V10-V11').State -in @('Running','Queued')){throw 'R20 production task is active'}
 if(@(Get-R18BlockingGpuProcesses).Count){throw 'GPU is occupied by another process'}
}
if($Mode -eq 'Start'){
 foreach($f in @($Approval,$Handoff)){if(!(Test-Path $f)){throw "Missing $f"}}
 $existing=Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
 if($existing -and $existing.State -in @('Running','Queued')){throw 'Duplicate C2-A start rejected'}
 Test-NoOtherGpuWork
 if((Test-Path $job) -and !$Resume){throw 'Existing JobId: use explicit Resume after inspection'}
 New-Item -ItemType Directory "$job/logs" -Force | Out-Null
 ApprovalCheck 'c2_smoke';ApprovalCheck 'c2_train'
 if($Resume){
  if(!(Test-Path "$job/exit_code.txt")){throw 'Resume requires prior terminal exit record'}
  if((Get-Content "$job/exit_code.txt" -Raw).Trim() -eq '0'){throw 'Completed C2-A job cannot be restarted'}
  $archive="$job/prior-attempt-$(Get-Date -Format yyyyMMdd-HHmmss)";New-Item -ItemType Directory $archive | Out-Null
  foreach($f in @('status.json','exit_code.txt','failure.txt','stop.requested')){if(Test-Path "$job/$f"){Move-Item "$job/$f" "$archive/$f"}}
 }else{
  Copy-Item $Approval "$job/approval-at-launch.json";Copy-Item $Handoff "$job/handoff-accepted.json"
  State 'registered' 'launch'
 }
 $args='-NoProfile -NonInteractive -WindowStyle Hidden -File "{0}" -Mode Run -JobId "{1}" -Approval "{2}" -Handoff "{3}"' -f $PSCommandPath,$JobId,$Approval,$Handoff
 if($Resume){$args+=' -Resume'}
 $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument $args -WorkingDirectory $repo
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
 Start-ScheduledTask -TaskName $task
 "C2-A launched: $JobId; task: $task; logs: $job/logs; final exit: $job/exit_code.txt";exit 0
}
# ---- Mode Run (scheduled task) ----
New-Item -ItemType Directory "$job/logs" -Force | Out-Null
$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
$script:stages=if($Resume -and (Test-Path "$job/stages.json")){Get-Content "$job/stages.json" -Raw | ConvertFrom-Json -AsHashtable}else{@{}}
function Stage([string]$label,[string]$python,[string[]]$arguments,[int]$expected=0){
 if(Test-Path "$job/stop.requested"){throw 'Cooperative C2-A stop requested'}
 if($Resume -and $script:stages.ContainsKey($label) -and $script:stages[$label].success){return}
 Test-NoOtherGpuWork2
 $dir="$job/logs/$label-$(Get-Date -Format yyyyMMdd-HHmmssfff)"
 State 'running' $label
 $r=Invoke-R5AChildProcess -PythonPath $python -PythonArgs $arguments -WorkingDirectory $repo -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 15
 $r | ConvertTo-Json -Depth 8 | Set-Content "$dir/process.json"
 Set-Content "$dir/exit_code.txt" $r.Code
 $script:stages[$label]=@{success=($r.Code -eq $expected -and $r.CleanupOk);code=$r.Code;cleanup=$r.CleanupOk;logs=$dir}
 $script:stages | ConvertTo-Json -Depth 8 | Set-Content "$job/stages.json"
 if(!$script:stages[$label].success){throw "Stage $label failed: exit=$($r.Code), cleanup=$($r.CleanupOk)"}
}
function Test-NoOtherGpuWork2 {
 # The GPU mutex is held by this launcher; any other CUDA process while it is held is unexpected.
 if(@(Get-R18BlockingGpuProcesses).Count){throw 'Unexpected GPU process before next C2-A stage'}
}
$code=1;$gpuOwned=$false;$singleOwned=$false;$awake=$false
$single=[Threading.Mutex]::new($false,'Local\MMD-R18-Handoff');$gpu=$null
try{
 try{$singleOwned=$single.WaitOne(0)}catch [Threading.AbandonedMutexException]{$singleOwned=$true}
 if(!$singleOwned){throw 'Duplicate downstream launcher rejected'}
 Add-Type -Name Power -Namespace MmdR18C2 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
 if([MmdR18C2.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Unable to prevent sleep'};$awake=$true
 Test-NoOtherGpuWork
 $gpu=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
 try{$gpuOwned=$gpu.WaitOne(0)}catch [Threading.AbandonedMutexException]{$gpuOwned=$true}
 if(!$gpuOwned){throw 'GPU mutex occupied'}
 Test-NoOtherGpuWork2
 $health=Get-R5AResourceHealth -WorkingDirectory $repo
 if(!$health.Ok){throw "Resource baseline rejected: $($health.Reason)"}
 ApprovalCheck 'c2_smoke';ApprovalCheck 'c2_train'
 $env:MMD_R18_GPU_LEASE='owned'
 $c2base=@('--approval',$Approval,'--handoff',"$job/handoff-accepted.json",'--gate',"$job/c2-gate.json")
 $env:CUDA_VISIBLE_DEVICES='-1'
 if(!(Test-Path "$job/c2-gate.json")){Stage 'c2-gate' $deim @('r18_c2.py','gate','--upstream',$up,'--handoff',"$job/handoff-accepted.json",'--output',"$job/c2-gate.json")}
 if(!(Test-Path "$job/c2-parent/parent_check.json")){Stage 'c2-parent-check' $deim (@('r18_c2.py','parent-check','--output',"$job/c2-parent")+$c2base)}
 $env:CUDA_VISIBLE_DEVICES='0';$c2smoke="$job/c2-smoke";$c2train="$job/c2-train"
 $c2fit=@('r18_c2.py','fit','--output',$c2smoke,'--until-epoch','1','--stop-file',"$job/stop.requested")+$c2base
 if($Resume -and (Test-Path "$c2smoke/last.pth")){$c2fit+='--resume'}
 Stage 'c2-smoke-epoch1' $deim $c2fit 75
 Stage 'c2-smoke-epoch2' $deim (@('r18_c2.py','fit','--output',$c2smoke,'--until-epoch','2','--resume','--stop-file',"$job/stop.requested")+$c2base) 75
 Stage 'c2-smoke-export' $deim (@('r18_c2.py','collect','--run',$c2smoke,'--output',"$job/c2-preview",'--preview')+$c2base)
 Stage 'c2-smoke-native' $deim @('r18_c2.py','native_score','--output',"$job/c2-preview")
 Stage 'c2-smoke-score' $fusion @('r17_astra_score.py','--candidate-dir',"$job/c2-preview",'--output',"$job/c2-preview-score",'--slot','deim','--preview')
 Stage 'c2-smoke-admit' $deim @('r18_c2.py','admit','--run',$c2smoke,'--output',"$job/c2-preview")
 $c2fit=@('r18_c2.py','fit','--output',$c2train,'--smoke',"$c2smoke/cuda_admission.json",'--stop-file',"$job/stop.requested")+$c2base
 if($Resume -and (Test-Path "$c2train/last.pth")){$c2fit+='--resume'}
 Stage 'c2-train' $deim $c2fit
 Stage 'c2-final-export' $deim (@('r18_c2.py','collect','--run',$c2train,'--output',"$job/c2-final")+$c2base)
 Stage 'c2-final-native' $deim @('r18_c2.py','native_score','--output',"$job/c2-final")
 Stage 'c2-final-score' $fusion @('r17_astra_score.py','--candidate-dir',"$job/c2-final",'--output',"$job/c2-final-score",'--slot','deim')
 $env:CUDA_VISIBLE_DEVICES='-1'
 Stage 'seal' $py @('r18_control.py','seal','--folder',$job)
 $code=0
}catch{($_ | Out-String)+$_.ScriptStackTrace | Set-Content "$job/failure.txt"
 # A cooperative stop (exit 75 from the epoch-entry hook, clean cleanup, stop.requested present) is a resumable pause, never a failure.
 $ct=$script:stages['c2-train']
 if((Test-Path "$job/stop.requested") -and $ct -and $ct.code -eq 75 -and $ct.cleanup -eq $true){$code=75}
}finally{
 $env:MMD_R18_GPU_LEASE=''
 if($awake){[void][MmdR18C2.Power]::SetThreadExecutionState(2147483648)}
 if($gpuOwned){$gpu.ReleaseMutex()};if($gpu){$gpu.Dispose()}
 if($singleOwned){$single.ReleaseMutex()};$single.Dispose()
 Set-Content "$job/exit_code.txt" $code
 if($code -eq 75){State 'paused' 'c2-train-cooperative-stop' 'resumable; resume with -Mode Start -Resume'}
 else{State $(if($code -eq 0){'completed'}else{'failed'}) 'terminal'}
}
exit $code
