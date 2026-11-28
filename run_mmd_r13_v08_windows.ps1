#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Start','Run','Status','Stop')][string]$Mode,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$AfterR12JobId,
 [string]$TestZip,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$R10JobId='20261127-082551',
 [switch]$Resume
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$repo=$PSScriptRoot
$fusionPy='C:\Users\96451\.conda\envs\fusion\python.exe'
$deimPy=Join-Path $repo '.r11-envs/deim/Scripts/python.exe'
$root='runs/val/mmd-r13-v08-jobs';$pointer="$root/current-job.txt"
if(!$JobId -and $Mode -eq 'Start' -and !$Resume){$JobId=Get-Date -Format 'yyyyMMdd-HHmmss'}
if(!$JobId -and (Test-Path $pointer)){$JobId=(Get-Content $pointer -Raw).Trim()}
if(!$JobId){throw 'Provide the V08 JobId'}
$job="$root/job-$JobId";$stop="$job/stop.requested"
if($Mode -eq 'Status'){Get-Content "$job/status.json";if(Test-Path "$job/exit_code.txt"){Get-Content "$job/exit_code.txt"};"Logs: $job";exit 0}
if($Mode -eq 'Stop'){if(!(Test-Path "$job/plan.json")){throw 'Unknown V08 JobId'};Set-Content $stop stop -Encoding ascii;"V08 cooperative stop requested: $stop";exit 0}
function CodeIdentity {
 # Python owns the exhaustive production-code manifest, including dependency
 # bytes and the frozen upstream source ZIP identity. Keep the launcher's two
 # runtime binaries in the identity as well.
 $identityText=& $fusionPy 'r13_v08_submission.py' 'source-identity' 2>&1
 if($LASTEXITCODE -ne 0){throw "V08 source identity failed: $identityText"}
 try{$identity=$identityText -join "`n"|ConvertFrom-Json}catch{throw 'V08 source-identity did not return JSON'}
 foreach($python in @($fusionPy,$deimPy)){if(!(Test-Path -LiteralPath $python)){throw "Required Python runtime missing: $python"};$identity|Add-Member -NotePropertyName ("runtime_"+([IO.Path]::GetFileName((Split-Path -Parent $python)))) -NotePropertyValue ((Get-FileHash -LiteralPath $python -Algorithm SHA256).Hash) -Force}
 return ($identity|ConvertTo-Json -Depth 30 -Compress)
}
if($Mode -eq 'Start'){
 if(!$AfterR12JobId){throw 'Require -AfterR12JobId; V08 waits for the complete R12 pipeline, including scoring'}
 if(!$TestZip){throw 'Require -TestZip'}
 if($Resume){if(!(Test-Path "$job/plan.json")){throw 'Cannot resume: plan.json is missing'}}elseif(Test-Path $job){throw 'Use -Resume for an existing V08 JobId; prior attempts are preserved'}
 Get-Item $fusionPy,$deimPy,$TestZip | Out-Null
 $task=Get-ScheduledTask -TaskName MMD-R13-V08 -ErrorAction SilentlyContinue
 if($task -and $task.State -in @('Running','Queued')){throw 'MMD-R13-V08 task is already active; refusing to register or restart it'}
 # Resolve and validate every identity/input before changing a stop marker or
 # any prior result record.
 $identity=CodeIdentity
 if($Resume){
  $plan=Get-Content "$job/plan.json" -Raw|ConvertFrom-Json
  if($plan.after_r12_job_id -ne $AfterR12JobId -or $plan.r10_job_id -ne $R10JobId -or [IO.Path]::GetFullPath($TestZip) -ne $plan.test_zip){throw 'Resume inputs differ from the saved plan'}
  if($plan.code_identity -ne $identity){throw 'V08 source/config/runtime changed since original scheduling'}
  $history=Join-Path $job ('resume-history-{0}' -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
  New-Item -ItemType Directory $history|Out-Null
  foreach($name in @('stop.requested','exit_code.txt','status.json','failure.txt')){if(Test-Path (Join-Path $job $name)){Move-Item (Join-Path $job $name) (Join-Path $history $name)}}
 }else{
  New-Item -ItemType Directory $job -Force|Out-Null
  $plan=@{test_zip=(Get-Item $TestZip).FullName;after_r12_job_id=$AfterR12JobId;r10_job_id=$R10JobId;code_identity=$identity}
  $plan|ConvertTo-Json|Set-Content "$job/plan.json"
 }
 $engine=(Get-Process -Id $PID).Path
 $arguments='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId {1}' -f $PSCommandPath,$JobId
 $action=New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName MMD-R13-V08 -Action $action -Principal $principal -Settings $settings -Force|Out-Null
 Set-Content $pointer $JobId;Start-ScheduledTask MMD-R13-V08
 "V08 started: $JobId; logs: $job; exit: $job/exit_code.txt";exit 0
}
$env:YOLO_OFFLINE='true';$env:YOLO_AUTOINSTALL='false'
$code=1;$owned=$false;$mutex=$null;$awake=$false;$stage='initializing';$attemptDir=$null
function CheckStop{if(Test-Path $stop){$script:code=75;throw 'User requested V08 stop'}}
function Publish($state){@{state=$state;stage=$stage;job_id=$JobId;attempt=$attemptDir;logs=$job}|ConvertTo-Json|Set-Content "$job/status.json"}
try{
 . "$repo/r5a_windows_process.ps1"
 $plan=Get-Content "$job/plan.json" -Raw|ConvertFrom-Json
 if($plan.code_identity -ne (CodeIdentity)){throw 'V08 source/config/runtime changed after scheduling'}
 $attempts=@(Get-ChildItem $job -Directory -Filter 'attempt-*' -ErrorAction SilentlyContinue)
 $attemptNo=1;if($attempts.Count){$nums=@($attempts|ForEach-Object{if($_.Name -match 'attempt-(\d+)'){[int]$Matches[1]}});$attemptNo=[int](($nums|Measure-Object -Maximum).Maximum)+1}
 $attemptDir=Join-Path $job ('attempt-{0:D3}' -f $attemptNo);New-Item -ItemType Directory $attemptDir|Out-Null
 # R12 exit_code is written only after all scheduled stages, including scoring, complete.
 $dependency="runs/val/mmd-r12-jobs/job-$($plan.after_r12_job_id)"
 $stage='waiting-for-complete-R12';Publish 'waiting'
 while(!(Test-Path "$dependency/exit_code.txt")){CheckStop;Start-Sleep 30}
 $depStatus=Get-Content "$dependency/status.json" -Raw|ConvertFrom-Json
 for($poll=0;$poll -lt 30 -and (Get-Content "$dependency/exit_code.txt" -Raw).Trim() -eq '0' -and $depStatus.state -ne 'completed';$poll++){
  CheckStop;Start-Sleep 1;$depStatus=Get-Content "$dependency/status.json" -Raw|ConvertFrom-Json
 }
 if((Get-Content "$dependency/exit_code.txt" -Raw).Trim() -ne '0' -or $depStatus.state -ne 'completed'){throw 'R12 pipeline (including scoring) did not complete successfully; V08 will not acquire the GPU'}
 CheckStop
 $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
 while(!$owned){CheckStop;try{$owned=$mutex.WaitOne(1000)}catch [Threading.AbandonedMutexException]{$owned=$true}}
 $pids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid'|Where-Object{$_ -match '^\s*\d+\s*$'}|ForEach-Object{[int]$_})
 if(@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue|Where-Object{$_.Id -in $pids}).Count){throw 'Existing CUDA Python workload remains active; preserving it and refusing V08'}
 $health=Get-R5AResourceHealth -WorkingDirectory $repo;if(!$health.Ok){throw "GPU/system health not ready: $($health.Reason)"}
 Add-Type -Name Power -Namespace MmdV08 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
 if([MmdV08.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Cannot prevent idle sleep'};$awake=$true
 $r10="runs/val/mmd-r10-rtdetr-full-jobs/job-$($plan.r10_job_id)"
 $trainingExit=(Get-Content "$r10/training_exit_path.txt" -Raw).Trim()
 $common=@('--v06-result',"$r10/F3-RTfull",'--rt-run',"mmd-r10-rtdetr-full-$($plan.r10_job_id)-train",'--rt-training-exit',$trainingExit,
  '--rt-cache',"$r10/test-candidates",'--test-zip',[string]$plan.test_zip,'--deim-cache',"$job/deim-test-candidates",'--result-dir',"$job/V08",'--stop-file',$stop,
  '--deim-run','mmd-r12-deim-L-1024-b2-20261127-221714-train')
 foreach($stage in @('deim-check','preflight','collect','validate','pack','verify','audit','project','final')){
  CheckStop;Publish 'running';$dir=Join-Path $attemptDir $stage;New-Item -ItemType Directory $dir|Out-Null
  if($stage -eq 'deim-check'){$python=$deimPy;$pythonArgs=@('r11_deim.py','inspect','--complete','--name','mmd-r12-deim-L-1024-b2-20261127-221714-train','--profile','L-1024-b2')}
  elseif($stage -eq 'collect'){$python=$deimPy;$pythonArgs=@('r13_v08_submission.py',$stage)+$common}
  else{$python=$fusionPy;$pythonArgs=@('r13_v08_submission.py',$stage)+$common}
  $r=Invoke-R5AChildProcess -PythonPath $python -PythonArgs $pythonArgs -WorkingDirectory $repo -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 30
  Set-Content "$dir/exit_code.txt" $r.Code -Encoding ascii;$r|ConvertTo-Json -Depth 6|Set-Content "$dir/process.json"
  $code=$r.Code;if($code -ne 0 -or !$r.CleanupOk){if($code -eq 0){$code=80};throw "V08 stage $stage failed: $code"}
 }
 $code=0
}catch{$_|Format-List * -Force|Out-String|Set-Content "$job/failure.txt";if(Test-Path $stop){$code=75}elseif($code -in @(0,1)){$code=80}}
finally{
 if($attemptDir){Set-Content "$attemptDir/exit_code.txt" $code -Encoding ascii;if($code -ne 0 -and (Test-Path "$job/failure.txt")){Copy-Item "$job/failure.txt" "$attemptDir/failure.txt" -Force}}
 if($awake){[void][MmdV08.Power]::SetThreadExecutionState(2147483648)}
 if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}
 Set-Content "$job/exit_code.txt" $code -Encoding ascii;Publish $(if($code -eq 0){'completed'}elseif($code -eq 75){'stopped'}else{'failed'})
}
exit $code
