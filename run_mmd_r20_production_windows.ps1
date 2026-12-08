#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Check','Start','Run','Status','Stop')][string]$Mode,
 [ValidatePattern('^[A-Za-z0-9_.-]+$')][string]$JobId,
 [switch]$Resume,
 [switch]$AuthorizeGPU,
 [string]$R18Job='runs/ops/r18-jobs/r18-night-01',
 [string]$TestIdentity='runs/data/mmd-test1000-identity/identity.json'
)
$ErrorActionPreference='Stop';Set-Location $PSScriptRoot
$fusion='C:/Users/96451/.conda/envs/fusion/python.exe';$deim="$PSScriptRoot/.r11-envs/deim/Scripts/python.exe"
$root='runs/val/mmd-r20-production';$pointer="$root/current-job.txt";$taskName='MMD-R20-V10-V11'
if(!$JobId -and $Mode -in @('Start','Check')){$JobId=Get-Date -Format 'yyyyMMdd-HHmmss'}
if(!$JobId -and (Test-Path $pointer)){$JobId=(Get-Content $pointer -Raw).Trim()}
if(!$JobId){throw 'Provide JobId'}
$job="$root/job-$JobId"
if($Mode -eq 'Status'){
 Get-Content "$job/status.json" -ErrorAction SilentlyContinue
 if(Test-Path "$job/exit_code.txt"){"Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())"}
 "Logs: $job/attempt-*; outputs: $job/V10, $job/V11";exit 0
}
if($Mode -eq 'Stop'){if(!(Test-Path $job)){throw 'Unknown production job'};Set-Content "$job/stop.requested" stop;"Cooperative stop requested; logs: $job";exit 0}
. "$PSScriptRoot/r5a_windows_process.ps1"
. "$PSScriptRoot/r18_windows_gpu.ps1" # Read-only GPU process classification, no R18 mutations.
$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONUTF8='1';$env:YOLO_OFFLINE='true';$env:YOLO_AUTOINSTALL='false'
function Assert-R18Complete([string]$path){
 if(!(Test-Path "$path/exit_code.txt") -or !(Test-Path "$path/status.json")){throw 'R18 has no terminal record; no GPU takeover'}
 $code=(Get-Content "$path/exit_code.txt" -Raw).Trim()
 $s=Get-Content "$path/status.json" -Raw|ConvertFrom-Json
 if($code -eq '0'){
  if($s.state -ne 'completed' -or $s.stage -ne 'terminal'){throw 'R18 must finish training, export, score and sealing'}
 }elseif($code -eq '75' -and $s.state -eq 'paused' -and $s.stage -eq 'cascade-train-safe-pause'){
  # Explicitly authorized, resumable safe pause (not Final48, not a failure). Re-verify the record and checkpoints.
  $p=Get-Content "$path/safe-pause.json" -Raw|ConvertFrom-Json
  if($p.schema -ne 'mmd-r18-safe-pause-v1' -or $p.state -ne 'paused' -or $p.resumable -ne $true -or $p.final48_complete -ne $false -or $p.training_failure -ne $false -or $p.stage_exit_code -ne 75 -or $p.stage_cleanup_ok -ne $true){throw 'R18 safe-pause record is not a clean resumable pause'}
  $st=(Get-Content "$path/stages.json" -Raw|ConvertFrom-Json).'cascade-train'
  if($st.code -ne 75 -or $st.cleanup -ne $true){throw 'R18 cascade-train stage record differs from safe pause'}
  foreach($f in $p.files.PSObject.Properties){
   $file=Join-Path "$path/cascade-train" $f.Name
   if(!(Test-Path $file) -or (Get-Item $file).Length -ne $f.Value.bytes -or (Get-FileHash $file -Algorithm SHA256).Hash.ToLower() -ne $f.Value.sha256){throw "R18 paused checkpoint/state differs: $($f.Name)"}
  }
 }else{throw 'R18 has not completed successfully or been safely paused; no GPU takeover'}
 $tasks=@(Get-ScheduledTask | Where-Object {$_.TaskName -like 'MMD-R18-*' -and $_.State -in @('Running','Queued')})
 if($tasks.Count){throw 'An R18 task is still active; preserved'}
}
function Assert-Idle {
 if(@(Get-R18BlockingGpuProcesses).Count){throw 'GPU still occupied; no workload interrupted'}
}
function SourceIdentity {
 $v=& $fusion r20_production.py source-identity 2>&1
 if($LASTEXITCODE -ne 0){throw "Production source identity failed: $v"}
 return ($v -join "`n").Trim()
}
if($Mode -eq 'Start'){
 if(!$AuthorizeGPU){throw 'Start requires separate user authorization: -AuthorizeGPU'}
 Assert-R18Complete $R18Job;Assert-Idle
 $task=Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
 if($task -and $task.State -in @('Running','Queued')){throw 'V10/V11 production already active'}
 $sourceIdentity=SourceIdentity
 if(Test-Path $job){
  if(!$Resume){throw 'Existing production directory; use Resume with same JobId'}
  $plan=Get-Content "$job/plan.json" -Raw|ConvertFrom-Json
  if($plan.source_identity -ne $sourceIdentity -or $plan.test_identity_sha256 -ne (Get-FileHash $TestIdentity -Algorithm SHA256).Hash.ToLower()){throw 'Sources/identity changed; preserve failed job and diagnose before recovery'}
  $history="$job/resume-$(Get-Date -Format yyyyMMdd-HHmmssfff)";New-Item -ItemType Directory $history|Out-Null
  foreach($n in @('exit_code.txt','status.json','failure.txt','stop.requested')){if(Test-Path "$job/$n"){Move-Item "$job/$n" "$history/$n"}}
 }else{
  New-Item -ItemType Directory $job -Force|Out-Null
  @{schema='mmd-r20-v10-v11-launch-v1';source_identity=$sourceIdentity;test_identity=(Get-Item $TestIdentity).FullName;test_identity_sha256=(Get-FileHash $TestIdentity -Algorithm SHA256).Hash.ToLower();r18_job=(Get-Item $R18Job).FullName;gpu_authorized=$true;versions=@('V10','V11')}|ConvertTo-Json -Depth 8|Set-Content "$job/plan.json"
 }
 $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument ('-NoProfile -NonInteractive -WindowStyle Hidden -File "{0}" -Mode Run -JobId "{1}"' -f $PSCommandPath,$JobId) -WorkingDirectory $PSScriptRoot
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask $taskName -Action $action -Principal $principal -Settings $settings -Force|Out-Null
 Set-Content $pointer $JobId;Start-ScheduledTask $taskName
 "V10 -> V11 launched: $JobId; logs: $job/attempt-*/V*/<stage>/stdout.log, stderr.log; final exit: $job/exit_code.txt";exit 0
}
if($Mode -eq 'Check'){
 # This mode is CPU-only and does not query, acquire or wait for the GPU.
 $checkJob="$root/cpu-check-$JobId"
 New-Item -ItemType Directory $checkJob -Force|Out-Null
 foreach($version in @('V10','V11')){
  foreach($phase in @('preflight','adapter_check')){
   $dir="$checkJob/logs/$version/$phase";New-Item -ItemType Directory $dir -Force|Out-Null
   $python=if($phase -eq 'adapter_check'){$deim}else{$fusion}
   $r=Invoke-R5AChildProcess -PythonPath $python -PythonArgs @('r20_production.py',$phase,'--version',$version,'--job',$checkJob,'--test-identity',$TestIdentity) -WorkingDirectory $PSScriptRoot -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log"
   Set-Content "$dir/exit_code.txt" $r.Code
   if($r.Code -ne 0 -or !$r.CleanupOk){throw "CPU check $version/$phase failed; logs: $dir"}
  }
 }
 "V10/V11 CPU checks passed; logs: $checkJob/logs; no CUDA started";exit 0
}
$code=1;$attempt=$null;$stage='initializing';$version='V10';$gpu=$null;$owned=$false;$awake=$false
function State($s){@{state=$s;version=$version;stage=$stage;logs=$attempt;job_id=$JobId}|ConvertTo-Json|Set-Content "$job/status.json"}
try{
 $plan=Get-Content "$job/plan.json" -Raw|ConvertFrom-Json
 if($plan.schema -ne 'mmd-r20-v10-v11-launch-v1' -or !$plan.gpu_authorized -or $plan.source_identity -ne (SourceIdentity)){throw 'Production launch plan/source differs'}
 if((Get-FileHash $plan.test_identity -Algorithm SHA256).Hash.ToLower() -ne $plan.test_identity_sha256){throw 'Test identity changed'}
 Assert-R18Complete $plan.r18_job
 $num=@(Get-ChildItem $job -Directory -Filter 'attempt-*').Count+1
 $attempt="$job/attempt-$('{0:D3}' -f $num)";New-Item -ItemType Directory $attempt|Out-Null
 Copy-Item r20_production.py,run_mmd_r20_production_windows.ps1,mmd_r20_v10.json,mmd_r20_v11.json $attempt
 foreach($version in @('V10','V11')){
  $phases=if(Test-Path "$job/$version/final_validation.json"){@('final')}else{@('preflight','adapter_check','collect','pack','verify','audit','project','final')}
  foreach($stage in $phases){
   if(Test-Path "$job/stop.requested"){$code=75;throw 'Stopped at stage boundary'}
   State 'running';$dir="$attempt/$version/$stage";New-Item -ItemType Directory $dir -Force|Out-Null
   $python=if($stage -in @('adapter_check','collect')){$deim}else{$fusion}
   if($stage -eq 'collect' -and !(Test-Path "$job/$version/deimv2-candidates/report.json")){
    Assert-R18Complete $plan.r18_job
    $gpu=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
    try{$owned=$gpu.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
    if(!$owned){throw 'GPU mutex busy; no automatic takeover or waiting'}
    Assert-Idle
    if(!('MmdR20.Power' -as [type])){Add-Type -Name Power -Namespace MmdR20 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);' -ErrorAction Stop}
    if([MmdR20.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Cannot prevent idle sleep'};$awake=$true
   }
   $r=Invoke-R5AChildProcess -PythonPath $python -PythonArgs @('r20_production.py',$stage,'--version',$version,'--job',$job,'--test-identity',[string]$plan.test_identity) -WorkingDirectory $PSScriptRoot -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 15
   $r|ConvertTo-Json -Depth 6|Set-Content "$dir/process.json";Set-Content "$dir/exit_code.txt" $r.Code
   $code=$r.Code;if($code -ne 0 -or !$r.CleanupOk){throw "Production $version/$stage failed: $code"}
   if($owned){[void][MmdR20.Power]::SetThreadExecutionState(2147483648);$awake=$false;$gpu.ReleaseMutex();$owned=$false;$gpu.Dispose();$gpu=$null}
  }
  Set-Content "$job/$version/exit_code.txt" 0
 }
 $code=0
}catch{$_|Out-String|Set-Content "$job/failure.txt";if($code -eq 0){$code=80}}
finally{
 if($awake){[void][MmdR20.Power]::SetThreadExecutionState(2147483648)}
 if($owned){$gpu.ReleaseMutex()};if($gpu){$gpu.Dispose()}
 if($code -ne 0 -and (Test-Path "$job/$version")){Set-Content "$job/$version/exit_code.txt" $code}
 Set-Content "$job/exit_code.txt" $code;State $(if($code -eq 0){'completed'}else{'failed'})
}
exit $code
