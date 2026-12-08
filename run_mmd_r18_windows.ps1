#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Register','Start','Run','Status','Stop','Check','Recover')][string]$Mode,
 [ValidatePattern('^[A-Za-z0-9_.-]+$')][string]$JobId='r18-night-01',
 [string]$Approval='runs/ops/r18-approved.json', # File path only; decoded policy uses approvalRecord.
 [switch]$Resume
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$repo=$PSScriptRoot;$job="runs/ops/r18-jobs/$JobId";$up='runs/val/mmd-r15-jobs/job-20261129-003315'
$task="MMD-R18-$JobId";$py="$repo/.r18-envs/cascade/Scripts/python.exe"
$fusion='C:/Users/96451/.conda/envs/fusion/python.exe';$deim="$repo/.r11-envs/deim/Scripts/python.exe"
if($Mode -in @('Check','Recover')){$job="runs/ops/r18-inspections/$JobId-$(Get-Date -Format yyyyMMdd-HHmmssfff)"}
if($Mode -eq 'Status'){
 Get-Content "$job/status.json" -ErrorAction SilentlyContinue
 if(Test-Path "$job/exit_code.txt"){"Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())"}
 "Logs: $job/logs";exit 0
}
if($Mode -eq 'Stop'){
 if(!(Test-Path $job)){throw 'Unknown R18 job'}
 Set-Content "$job/stop.requested" ([DateTime]::UtcNow.ToString('o'))
 "R18 cooperative stop requested: $JobId; logs: $job/logs; no upstream process touched";exit 0
}
. "$repo/r5a_windows_process.ps1"
. "$repo/r18_windows_gpu.ps1"
function State([string]$state,[string]$stage,[string]$detail=''){
 @{state=$state;stage=$stage;detail=$detail;utc=[DateTime]::UtcNow.ToString('o');job=$JobId} | ConvertTo-Json | Set-Content "$job/status.json"
}
function ApprovalCheck {
 $dir="$job/logs/authorization-$(Get-Date -Format yyyyMMdd-HHmmssfff)"
 $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs @('r18_control.py','check','--approval',$Approval) -WorkingDirectory $repo -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log"
 Set-Content "$dir/exit_code.txt" $r.Code
 if($r.Code -ne 0 -or !$r.CleanupOk){Set-Content "$job/exit_code.txt" 1;State 'failed' 'authorization';throw 'R18 user approval or frozen identity failed'}
 return (Get-Content $Approval -Raw | ConvertFrom-Json)
}
function Snapshot([bool]$owned=$false){
 $procs=@(Get-CimInstance Win32_Process)
 $roots=@($procs | Where-Object {($_.Name -eq 'pwsh.exe' -and $_.CommandLine -match 'run_mmd_r15_windows.ps1' -and $_.CommandLine -match '20261129-003315' -and $_.CommandLine -match '-Mode Run') -or $_.Name -match '^python(w)?\.exe$'})
 $ids=[Collections.Generic.HashSet[int]]::new()
 foreach($p in $roots){[void]$ids.Add([int]$p.ProcessId)}
 do{$before=$ids.Count;foreach($p in $procs){if($ids.Contains([int]$p.ParentProcessId)){[void]$ids.Add([int]$p.ProcessId)}}}while($ids.Count -gt $before)
 # This launcher's own descendants (approval/handoff checks, stage children) are never upstream; one that just exited can still be listed with a null command line.
 $mine=[Collections.Generic.HashSet[int]]::new();[void]$mine.Add([int]$PID)
 do{$before=$mine.Count;foreach($p in $procs){if($mine.Contains([int]$p.ParentProcessId)){[void]$mine.Add([int]$p.ProcessId)}}}while($mine.Count -gt $before)
 $ids.ExceptWith($mine)
 $upstream=@($procs | Where-Object {$ids.Contains([int]$_.ProcessId)} | Select-Object ProcessId,ParentProcessId,Name,CommandLine)
 $gpu=@(Get-R18BlockingGpuProcesses)
 $free=$owned
 if(!$owned){
  $probe=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
  try{try{$free=$probe.WaitOne(0)}catch [Threading.AbandonedMutexException]{$free=$true};if($free){$probe.ReleaseMutex()}}finally{$probe.Dispose()}
 }
 $s=@{sampled_utc=[DateTime]::UtcNow.ToString('o');upstream_task_running=((Get-ScheduledTask -TaskName 'MMD-R15-Queue').State -eq 'Running');upstream_processes=$upstream;gpu_query_ok=$true;process_query_ok=$true;gpu_compute_pids=$gpu;gpu_mutex_free=$free;duplicate_downstream=$false}
 $s | ConvertTo-Json -Depth 8 | Set-Content "$job/live.json"
}
function Classify([bool]$owned=$false){
 Snapshot $owned
 $dir="$job/logs/handoff-$(Get-Date -Format yyyyMMdd-HHmmssfff)"
 $args=@('r18_handoff.py','--job',$up,'--live',"$job/live.json",'--output',"$job/handoff.json")
  if($script:approvalRecord.allow_known_archive_recovery){$args+=@('--allow-recovery','--recovery-output',"$job/recovery/verification-$(Get-Date -Format yyyyMMdd-HHmmssfff).json")}
 $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs $args -WorkingDirectory $repo -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 15
 Set-Content "$dir/exit_code.txt" $r.Code
 if($r.Code -ne 0 -or !$r.CleanupOk){throw 'Independent upstream classification failed'}
 return (Get-Content "$job/handoff.json" -Raw | ConvertFrom-Json)
}
function Stage([string]$label,[string]$python,[string[]]$arguments,[int]$expected=0){
  $script:cascadeFailure=$null
 if(Test-Path "$job/stop.requested"){throw 'Cooperative R18 stop requested'}
 $null=ApprovalCheck
 if($Resume -and $script:stages.ContainsKey($label) -and $script:stages[$label].success){return}
 Snapshot $true
 $fresh=Get-Content "$job/live.json" -Raw | ConvertFrom-Json
 if($fresh.upstream_task_running -or $fresh.upstream_processes.Count -or $fresh.gpu_compute_pids.Count){throw 'Process/GPU appeared before next R18 stage'}
  $dir="$job/logs/$label-$(Get-Date -Format yyyyMMdd-HHmmssfff)"
  if($label -in @('cascade-smoke-epoch1','cascade-smoke-epoch2','cascade-smoke-export','cascade-smoke-admit')){
   $arguments+=@('--failure-report',"$dir/cascade-failure.json",'--stage-id',$label)
  }
 State 'running' $label
 $r=Invoke-R5AChildProcess -PythonPath $python -PythonArgs $arguments -WorkingDirectory $repo -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 15
 $r | ConvertTo-Json -Depth 8 | Set-Content "$dir/process.json"
 Set-Content "$dir/exit_code.txt" $r.Code
 $script:stages[$label]=@{success=($r.Code -eq $expected -and $r.CleanupOk);code=$r.Code;cleanup=$r.CleanupOk;logs=$dir}
 $script:stages | ConvertTo-Json -Depth 8 | Set-Content "$job/stages.json"
  if(!$script:stages[$label].success){
   $script:cascadeFailure=@{label=$label;process=$r;logs=$dir}
   throw "Stage $label failed: exit=$($r.Code), cleanup=$($r.CleanupOk)"
  }
}
function RequireCascadeFallback {
  $f=$script:cascadeFailure
  if($null -eq $f){throw 'No completed Cascade failure evidence; control failure prohibits fallback'}
  if($f.label -notin @('cascade-smoke-epoch1','cascade-smoke-epoch2','cascade-smoke-export','cascade-smoke-admit')){throw 'Stage is not an eligible Cascade admission operation'}
  $r=$f.process
  if($r.Code -ne 1 -or $r.CleanupOk -ne $true -or $r.ActiveProcessesAfterCleanup -ne 0 -or $r.TimedOut -ne $false -or $null -ne $r.JobQueryError){throw 'Unknown exit, timeout or cleanup failure prohibits fallback'}
  $path="$($f.logs)/cascade-failure.json"
  if(!(Test-Path $path)){throw 'No typed Cascade failure report; unknown failure prohibits fallback'}
  $e=Get-Content $path -Raw | ConvertFrom-Json
  $mode=switch($f.label){'cascade-smoke-export'{'collect'} 'cascade-smoke-admit'{'admit'} default{'fit'}}
  if($e.schema -ne 'mmd-r18-cascade-failure-v1' -or $e.stage -ne $f.label -or $e.mode -ne $mode -or $e.exit_code -ne $r.Code -or $e.fallback_eligible -ne $true -or !$e.reason -or $e.runtime_sha256 -ne (Get-FileHash "$repo/r18_cascade.py" -Algorithm SHA256).Hash.ToLower()){
   throw 'Cascade failure is not a bound engineering/admission failure'
  }
  if(Test-Path "$job/stop.requested"){throw 'Stop request prohibits fallback'}
  if(@($script:stages.Values | Where-Object {!$_.cleanup}).Count){throw 'Cleanup failure prohibits fallback'}
  $current=ApprovalCheck
  if('c2_smoke' -notin $current.operations){throw 'C2 Smoke is not currently authorized'}
  Snapshot $true
  $fresh=Get-Content "$job/live.json" -Raw | ConvertFrom-Json
  if($fresh.process_query_ok -ne $true -or $fresh.gpu_query_ok -ne $true -or $fresh.gpu_mutex_free -ne $true -or $fresh.duplicate_downstream -ne $false -or $fresh.upstream_task_running -or $fresh.upstream_processes.Count -or $fresh.gpu_compute_pids.Count){throw 'Processes, GPU or uncertain state prohibit fallback'}
  $health=Get-R5AResourceHealth -WorkingDirectory $repo
  if($health.Ok -ne $true){throw 'Resource handoff prohibits fallback'}
  @{stage=$f.label;failure_report=$path;failure_sha256=(Get-FileHash $path -Algorithm SHA256).Hash.ToLower();process=$r;decision='consider-c2-frozen-gate'} | ConvertTo-Json -Depth 8 | Set-Content "$job/cascade-fallback.json"
}
if($Mode -in @('Register','Start')){
 if((Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue).State -eq 'Running'){throw 'Duplicate R18 start rejected'}
 if($Mode -eq 'Start' -and !$Resume -and (Test-Path "$job/status.json") -and (Get-Content "$job/status.json" -Raw | ConvertFrom-Json).state -eq 'registered'){
  $null=ApprovalCheck
  Start-ScheduledTask -TaskName $task
  "R18 registered task launched: $JobId; logs: $job/logs; final exit: $job/exit_code.txt";exit 0
 }
 if((Test-Path $job) -and !$Resume){throw 'Existing JobId: use explicit Resume after inspection'}
 New-Item -ItemType Directory "$job/logs" -Force | Out-Null
  $approvalRecord=ApprovalCheck
  if('cascade_smoke' -notin $approvalRecord.operations){throw 'cascade_smoke must be approved for automatic handoff'}
 if($Resume){
  if(!(Test-Path "$job/exit_code.txt")){throw 'Resume requires prior terminal exit record'}
  if((Get-Content "$job/exit_code.txt" -Raw).Trim() -eq '0'){throw 'Completed R18 job cannot be restarted'}
  $archive="$job/prior-attempt-$(Get-Date -Format yyyyMMdd-HHmmss)";New-Item -ItemType Directory $archive | Out-Null
  foreach($f in @('status.json','exit_code.txt','failure.txt','stop.requested')){if(Test-Path "$job/$f"){Move-Item "$job/$f" "$archive/$f"}}
 }else{Copy-Item $Approval "$job/approval-at-launch.json";State 'registered' 'waiting-for-upstream'}
 $args='-NoProfile -NonInteractive -WindowStyle Hidden -File "{0}" -Mode Run -JobId "{1}" -Approval "{2}"' -f $PSCommandPath,$JobId,$Approval
 if($Resume){$args+=' -Resume'}
 $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument $args -WorkingDirectory $repo
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
 if($Mode -eq 'Start'){Start-ScheduledTask -TaskName $task}
 "R18 $Mode accepted: $JobId; logs: $job/logs; final exit: $job/exit_code.txt";exit 0
}
New-Item -ItemType Directory "$job/logs" -Force | Out-Null
$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
$script:approvalRecord=if($Mode -eq 'Check'){@{allow_known_archive_recovery=$false}}else{ApprovalCheck}
if($Mode -in @('Check','Recover')){
 $decision=Classify
 Set-Content "$job/exit_code.txt" 0
 State 'checked' 'upstream' "$($decision.classification): $($decision.action)"
 "R18 upstream $($decision.classification)/$($decision.action); logs: $job/logs; report: $job/handoff.json";exit 0
}
$code=1;$gpuOwned=$false;$singleOwned=$false;$awake=$false
$single=[Threading.Mutex]::new($false,'Local\MMD-R18-Handoff');$gpu=$null
$script:stages=if($Resume -and (Test-Path "$job/stages.json")){Get-Content "$job/stages.json" -Raw | ConvertFrom-Json -AsHashtable}else{@{}}
try{
 try{$singleOwned=$single.WaitOne(0)}catch [Threading.AbandonedMutexException]{$singleOwned=$true}
 if(!$singleOwned){throw 'Duplicate downstream handoff rejected'}
 Add-Type -Name Power -Namespace MmdR18 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
 if([MmdR18.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Unable to prevent sleep'};$awake=$true
 while($true){
  if(Test-Path "$job/stop.requested"){throw 'R18 wait stopped by user'}
  $decision=Classify
  State 'waiting' 'upstream' "$($decision.classification): $($decision.action)"
  if($decision.action -eq 'ready' -and $decision.accepted){break}
  if($decision.action -ne 'wait'){throw "Upstream blocked: $($decision.classification)"}
  Start-Sleep -Seconds 300
 }
 $gpu=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
 try{$gpuOwned=$gpu.WaitOne(0)}catch [Threading.AbandonedMutexException]{$gpuOwned=$true}
 if(!$gpuOwned){throw 'GPU mutex still occupied'}
 # Second full verification after stable terminal observation and lease acquisition.
 Start-Sleep -Seconds 10
 $decision=Classify $true
 if($decision.action -ne 'ready' -or !$decision.accepted){throw 'Upstream changed or GPU not released'}
 if(!(Test-Path "$job/handoff-accepted.json")){Copy-Item "$job/handoff.json" "$job/handoff-accepted.json"}
 Snapshot $true
 $fresh=Get-Content "$job/live.json" -Raw | ConvertFrom-Json
 if($fresh.upstream_task_running -or $fresh.upstream_processes.Count -or $fresh.gpu_compute_pids.Count){throw 'Processes appeared during independent verification'}
 $health=Get-R5AResourceHealth -WorkingDirectory $repo
 if(!$health.Ok){throw "Resource baseline rejected: $($health.Reason)"}
 $null=ApprovalCheck
 Snapshot $true
 $fresh=Get-Content "$job/live.json" -Raw | ConvertFrom-Json
 if($fresh.upstream_task_running -or $fresh.upstream_processes.Count -or $fresh.gpu_compute_pids.Count){throw 'Processes appeared before downstream launch'}
 $env:CUDA_VISIBLE_DEVICES='0';$env:MMD_R18_GPU_LEASE='owned'
 $smoke="$job/cascade-smoke";$formal="$job/cascade-train"
 $base=@('--approval',$Approval)
  $cascadePassed=$false;$script:cascadeFailure=$null
 try{
  $fit=@('r18_cascade.py','fit','--output',$smoke,'--until-epoch','1','--stop-file',"$job/stop.requested")+$base
  if($Resume -and (Test-Path "$smoke/last.pth")){$fit+='--resume'}
  Stage 'cascade-smoke-epoch1' $py $fit
  Stage 'cascade-smoke-epoch2' $py (@('r18_cascade.py','fit','--output',$smoke,'--until-epoch','2','--resume','--stop-file',"$job/stop.requested")+$base)
  Stage 'cascade-smoke-export' $py (@('r18_cascade.py','collect','--output',"$job/cascade-preview",'--checkpoint',"$smoke/last.pth",'--preview')+$base)
  Stage 'cascade-smoke-score' $py @('r18_score.py','--candidate-dir',"$job/cascade-preview",'--output',"$job/cascade-preview-score",'--preview')
  Stage 'cascade-smoke-admit' $py @('r18_cascade.py','admit','--run',$smoke,'--output',"$job/cascade-preview",'--score',"$job/cascade-preview-score")
  $cascadePassed=$true
 }catch{
  ($_ | Out-String)+$_.ScriptStackTrace | Set-Content "$job/cascade-admission-failure.txt"
   RequireCascadeFallback
 }
 if($cascadePassed){
   if('cascade_train' -in $script:approvalRecord.operations){
   $fit=@('r18_cascade.py','fit','--output',$formal,'--smoke',"$smoke/cuda_admission.json",'--stop-file',"$job/stop.requested")+$base
   if($Resume -and (Test-Path "$formal/last.pth")){$fit+='--resume'}
   Stage 'cascade-train' $py $fit
   foreach($ck in @('final','best')){
    Stage "cascade-$ck-export" $py (@('r18_cascade.py','collect','--output',"$job/cascade-$ck",'--checkpoint',"$formal/$ck.pth")+$base)
    Stage "cascade-$ck-score" $py @('r18_score.py','--candidate-dir',"$job/cascade-$ck",'--output',"$job/cascade-$ck-score",'--replace-f')
   }
  }
 }else{
  $c2base=@('--approval',$Approval,'--handoff',"$job/handoff-accepted.json",'--gate',"$job/c2-gate.json")
  $env:CUDA_VISIBLE_DEVICES='-1'
  Stage 'c2-gate' $deim @('r18_c2.py','gate','--upstream',$up,'--handoff',"$job/handoff-accepted.json",'--output',"$job/c2-gate.json")
  Stage 'c2-parent-check' $deim (@('r18_c2.py','parent-check','--output',"$job/c2-parent")+$c2base)
  $env:CUDA_VISIBLE_DEVICES='0';$c2smoke="$job/c2-smoke";$c2train="$job/c2-train"
  $c2fit=@('r18_c2.py','fit','--output',$c2smoke,'--until-epoch','1','--stop-file',"$job/stop.requested")+$c2base
  if($Resume -and (Test-Path "$c2smoke/last.pth")){$c2fit+='--resume'}
  Stage 'c2-smoke-epoch1' $deim $c2fit 75
  Stage 'c2-smoke-epoch2' $deim (@('r18_c2.py','fit','--output',$c2smoke,'--until-epoch','2','--resume','--stop-file',"$job/stop.requested")+$c2base) 75
  Stage 'c2-smoke-export' $deim (@('r18_c2.py','collect','--run',$c2smoke,'--output',"$job/c2-preview",'--preview')+$c2base)
  Stage 'c2-smoke-native' $deim @('r18_c2.py','native_score','--output',"$job/c2-preview")
  Stage 'c2-smoke-score' $fusion @('r17_astra_score.py','--candidate-dir',"$job/c2-preview",'--output',"$job/c2-preview-score",'--slot','deim','--preview')
  Stage 'c2-smoke-admit' $deim @('r18_c2.py','admit','--run',$c2smoke,'--output',"$job/c2-preview")
   if('c2_train' -in $script:approvalRecord.operations){
   $c2fit=@('r18_c2.py','fit','--output',$c2train,'--smoke',"$c2smoke/cuda_admission.json",'--stop-file',"$job/stop.requested")+$c2base
   if($Resume -and (Test-Path "$c2train/last.pth")){$c2fit+='--resume'}
   Stage 'c2-train' $deim $c2fit
   Stage 'c2-final-export' $deim (@('r18_c2.py','collect','--run',$c2train,'--output',"$job/c2-final")+$c2base)
   Stage 'c2-final-native' $deim @('r18_c2.py','native_score','--output',"$job/c2-final")
   Stage 'c2-final-score' $fusion @('r17_astra_score.py','--candidate-dir',"$job/c2-final",'--output',"$job/c2-final-score",'--slot','deim')
  }
 }
 Stage 'seal' $py @('r18_control.py','seal','--folder',$job)
 $code=0
}catch{($_ | Out-String)+$_.ScriptStackTrace | Set-Content "$job/failure.txt"}finally{
 $env:MMD_R18_GPU_LEASE=''
 if($awake){[void][MmdR18.Power]::SetThreadExecutionState(2147483648)}
 if($gpuOwned){$gpu.ReleaseMutex()};if($gpu){$gpu.Dispose()}
 if($singleOwned){$single.ReleaseMutex()};$single.Dispose()
 Set-Content "$job/exit_code.txt" $code
 State $(if($code -eq 0){'completed'}else{'failed'}) 'terminal'
}
exit $code
