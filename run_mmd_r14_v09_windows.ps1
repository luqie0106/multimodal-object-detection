#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Start','Run','Status','Stop')][string]$Mode,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
 [switch]$Resume,
 [string]$TestIdentity='runs/data/mmd-test1000-identity/identity.json'
)
$ErrorActionPreference='Stop';Set-Location $PSScriptRoot
$root='runs/val/mmd-r14-v09-jobs';$pointer="$root/current-job.txt"
$fusion='C:\Users\96451\.conda\envs\fusion\python.exe'
$rf=Join-Path $PSScriptRoot '.r12-envs/rfdetr/Scripts/python.exe'
if(!$JobId -and $Mode -eq 'Start' -and !$Resume){$JobId=Get-Date -Format 'yyyyMMdd-HHmmss'}
if(!$JobId -and (Test-Path $pointer)){$JobId=(Get-Content $pointer -Raw).Trim()}
if(!$JobId){throw 'Provide JobId'}
$job="$root/job-$JobId";$stop="$job/stop.requested";$taskName='MMD-R14-V09'
if($Mode -eq 'Status'){
 $s=Get-Content "$job/status.json" -Raw|ConvertFrom-Json
 "Status: $($s.state); stage: $($s.stage); logs: $($s.logs)"
 if(Test-Path "$job/exit_code.txt"){"Exit code: $(Get-Content "$job/exit_code.txt")"};exit
}
if($Mode -eq 'Stop'){Set-Content $stop stop;"Stop requested; logs: $job";exit}
function Identity{
 $raw=& $fusion r14_v09_submission.py source-identity 2>&1
 if($LASTEXITCODE -ne 0){throw "Source identity failed: $raw"}
 return ($raw -join "`n").Trim()
}
if($Mode -eq 'Start'){
 $task=Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
 if($task -and $task.State -in @('Running','Queued')){throw 'V09 active'}
 if((Test-Path $job) -and !$Resume){throw 'Existing job; preserve and use Resume'}
 $identity=Identity
  if($Resume){
   $plan=Get-Content "$job/plan.json" -Raw|ConvertFrom-Json
   if($plan.execution_protocol -ne 'mmd-v09-sealed-test-identity-v1'){
    throw 'Historical V09 job is immutable; restore its packaged source and Test1000.zip for legacy recovery, or use a new JobId.'
   }
   if($plan.test_identity_sha256 -ne (Get-FileHash $TestIdentity -Algorithm SHA256).Hash.ToLower()){
    throw 'Sealed Test1000 identity changed'
   }
  if($plan.code_identity -ne $identity){
   # Resume after a diagnosed code repair is explicit and keeps the prior plan.
   $history="$job/recovery-$(Get-Date -Format yyyyMMdd-HHmmss)";New-Item -ItemType Directory $history|Out-Null
   Copy-Item "$job/plan.json" "$history/plan.json"
   $plan.code_identity=$identity;$plan|ConvertTo-Json -Depth 8|Set-Content "$job/plan.json"
  }
  $history="$job/resume-$(Get-Date -Format yyyyMMdd-HHmmss)";New-Item -ItemType Directory $history|Out-Null
  foreach($n in @('exit_code.txt','status.json','failure.txt','stop.requested')){if(Test-Path "$job/$n"){Move-Item "$job/$n" "$history/$n"}}
 }else{
  New-Item -ItemType Directory $job -Force|Out-Null
   @{job_id=$JobId;recipe='mmd_r14_v09.json';code_identity=$identity;runtime_rf_sha256=(Get-FileHash $rf).Hash;runtime_fusion_sha256=(Get-FileHash $fusion).Hash;execution_protocol='mmd-v09-sealed-test-identity-v1';test_identity=(Get-Item $TestIdentity).FullName;test_identity_sha256=(Get-FileHash $TestIdentity -Algorithm SHA256).Hash.ToLower()}|ConvertTo-Json -Depth 8|Set-Content "$job/plan.json"
 }
 $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument ('-NoProfile -NonInteractive -WindowStyle Hidden -File "{0}" -Mode Run -JobId {1}' -f $PSCommandPath,$JobId) -WorkingDirectory $PSScriptRoot
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask $taskName -Action $action -Principal $principal -Settings $settings -Force|Out-Null
 Set-Content $pointer $JobId;Start-ScheduledTask $taskName
 "V09 launched: $JobId; logs: $job/attempt-*/<stage>/stdout.log, stderr.log; exit: $job/exit_code.txt";exit
}
. "$PSScriptRoot/r5a_windows_process.ps1"
$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONUTF8='1';$env:YOLO_OFFLINE='true';$env:YOLO_AUTOINSTALL='false'
$code=1;$owned=$false;$awake=$false;$mutex=$null;$stage='initializing';$attempt=$null
function Publish($state){@{state=$state;stage=$stage;logs=$attempt;job_id=$JobId}|ConvertTo-Json|Set-Content "$job/status.json"}
try{
  $plan=Get-Content "$job/plan.json" -Raw|ConvertFrom-Json
  if($plan.execution_protocol -ne 'mmd-v09-sealed-test-identity-v1' -or (Get-FileHash $plan.test_identity -Algorithm SHA256).Hash.ToLower() -ne $plan.test_identity_sha256){throw 'Require matching sealed Test1000 production plan'}
 if($plan.code_identity -ne (Identity)){throw 'Sources changed after scheduling'}
 $num=@(Get-ChildItem $job -Directory -Filter 'attempt-*').Count+1
 $attempt=Join-Path $job ('attempt-{0:D3}' -f $num);New-Item -ItemType Directory $attempt|Out-Null
 Copy-Item r14_v09_submission.py,r14_v09_rf_native.py,mmd_r14_v09.json,run_mmd_r14_v09_windows.ps1 $attempt
 foreach($stage in @('tests','preflight','collect','validate','pack','verify','audit','project','final')){
  if(Test-Path $stop){$code=75;throw 'V09 stopped at stage boundary'}
  Publish 'running';$dir="$attempt/$stage";New-Item -ItemType Directory $dir|Out-Null
   $python=$fusion;$args=@('r14_v09_submission.py',$stage,'--job',$job,'--test-identity',[string]$plan.test_identity)
  if($stage -eq 'tests'){$args=@('tests/test_r14_v09.py')}
  if($stage -eq 'collect'){
   $python=$rf;$mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
   while(!$owned){if(Test-Path $stop){$code=75;throw 'Stopped waiting for GPU'};try{$owned=$mutex.WaitOne(1000)}catch [Threading.AbandonedMutexException]{$owned=$true}}
   $pids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid'|Where-Object{$_ -match '^\s*\d+\s*$'}|ForEach-Object{[int]$_})
   if(@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue|Where-Object{$_.Id -in $pids}).Count){throw 'Existing CUDA Python workload; preserved'}
   Add-Type -Name Power -Namespace MmdV09 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
   if([MmdV09.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Cannot prevent idle sleep'};$awake=$true
  }
  $r=Invoke-R5AChildProcess -PythonPath $python -PythonArgs $args -WorkingDirectory $PSScriptRoot -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 15
  $r|ConvertTo-Json -Depth 6|Set-Content "$dir/process.json";Set-Content "$dir/exit_code.txt" $r.Code
  $code=$r.Code;if($code -ne 0 -or !$r.CleanupOk){throw "V09 stage $stage failed: $code"}
  if($stage -eq 'collect'){
   [void][MmdV09.Power]::SetThreadExecutionState(2147483648);$awake=$false
   $mutex.ReleaseMutex();$owned=$false;$mutex.Dispose();$mutex=$null
  }
 }
 $code=0
}catch{$_|Out-String|Set-Content "$job/failure.txt";if($code -eq 0){$code=80}}
finally{
 if($awake){[void][MmdV09.Power]::SetThreadExecutionState(2147483648)}
 if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}
 if($attempt){Set-Content "$attempt/exit_code.txt" $code}
 Set-Content "$job/exit_code.txt" $code;Publish $(if($code -eq 0){'completed'}else{'failed'})
}
exit $code
