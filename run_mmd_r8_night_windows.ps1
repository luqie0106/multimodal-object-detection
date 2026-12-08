#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Start','Run','Status','Stop')][string]$Mode,
 [switch]$IncludeYOLO26,
 [ValidatePattern('^[a-f0-9]{64}$')][string]$WeightsSha256,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$YOLO26SmokeJobId,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
 [string]$TestZip
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
. "$PSScriptRoot/r5a_windows_process.ps1"
. "$PSScriptRoot/r5a_windows_queue.ps1"
$py='C:\Users\96451\.conda\envs\fusion\python.exe';$engine=(Get-Process -Id $PID).Path
# Controller owns no GPU. Child workloads retain their existing MMD-* locks and admission checks.
$task='MMD_R8_Night';$root='runs/val/mmd-r8-night';$pointer="$root/current-job.txt"
if(!$JobId -and $Mode -eq 'Start'){$JobId=Get-Date -Format 'yyyyMMdd-HHmmss'}
if(!$JobId -and (Test-Path $pointer)){$JobId=(Get-Content $pointer -Raw).Trim()}
if(!$JobId){throw 'Provide a JobId or launch a night job first'}
$job="$root/job-$JobId";$stop="$job/stop.requested";$yName="mmd-r8-yolo26-$JobId-train"
if($Mode -eq 'Status'){
 Get-Content "$job/status.json"
 if(Test-Path "$job/exit_code.txt"){"Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())"}
 "Logs: $job";exit 0
}
if($Mode -eq 'Stop'){
 if(!(Test-Path $job)){throw 'Unknown night job'}
 Set-Content $stop -Value stop;"Cooperative stop requested: $stop";exit 0
}
if(!$TestZip){throw 'Provide official -TestZip'}
if($IncludeYOLO26 -and (!$WeightsSha256 -or !$YOLO26SmokeJobId)){throw 'YOLO26 requires its registered weights SHA and successful Smoke Job ID'}
function Publish([string]$State){
 @{state=$State;job_id=$JobId;include_yolo26=[bool]$IncludeYOLO26;e1_job=$script:e1Id;f3_job=$script:f3Id;yolo26_run=$yName;f3_failed=$script:f3Failed} | ConvertTo-Json | Set-Content "$job/status.json"
}
function ProcessStage([string]$Name,[string]$Executable,[string[]]$Arguments){
 if((Test-Path $stop) -and $Name -ne 'forward-stop'){throw 'Night stop requested'}
 Publish $Name
 $dir="$job/$Name";New-Item -ItemType Directory -Path $dir | Out-Null
 $r=Invoke-R5AChildProcess -PythonPath $Executable -PythonArgs $Arguments -WorkingDirectory $PSScriptRoot -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 30
 Set-Content "$dir/exit_code.txt" -Value $r.Code -Encoding ascii
 $r | ConvertTo-Json -Depth 5 | Set-Content "$dir/process.json"
 if(!$r.CleanupOk){throw "Owned child tree cleanup failed: $Name"}
 return $r
}
# Invoke-R5AChildProcess is a Python bootstrap launcher (-B -u -c ...); it cannot start pwsh. Child launchers only
# register and start their own scheduled task, so they run directly with separate stdout/stderr logs.
function LauncherStage([string]$Name,[string[]]$Arguments){
 if((Test-Path $stop) -and $Name -ne 'forward-stop'){throw 'Night stop requested'}
 Publish $Name
 $dir="$job/$Name";New-Item -ItemType Directory -Path $dir | Out-Null
 $text=($Arguments | ForEach-Object {ConvertTo-R5AWindowsArgument $_}) -join ' '
 $p=Start-Process -FilePath $engine -ArgumentList $text -WorkingDirectory $PWD.Path -RedirectStandardOutput "$dir/stdout.log" -RedirectStandardError "$dir/stderr.log" -NoNewWindow -Wait -PassThru
 Set-Content "$dir/exit_code.txt" -Value $p.ExitCode -Encoding ascii
 return [pscustomobject]@{Code=$p.ExitCode}
}
function Wait-ChildJob([string]$Directory,[string]$TaskName,[string]$Launcher,[string]$ChildId){
 $requested=$false;$launched=[DateTime]::UtcNow
 while(!(Test-Path "$Directory/exit_code.txt")){
  if((Test-Path $stop) -and !$requested){
   $null=LauncherStage 'forward-stop' @('-NoProfile','-File',$Launcher,'-Mode','Stop','-JobId',$ChildId)
   $requested=$true
  }
  # Only detect a dead launcher; never stop or time-limit a running healthy child.
  if(([DateTime]::UtcNow-$launched).TotalSeconds -gt 60){
   $t=Get-ScheduledTask -TaskName $TaskName
   if($t.State -ne 'Running'){throw "Child task exited without final exit evidence: $Directory"}
  }
  Start-Sleep -Seconds 15
 }
 # The child writes its exit file before releasing its GPU mutex. Wait for launcher cleanup too.
 while((Get-ScheduledTask -TaskName $TaskName).State -eq 'Running'){Start-Sleep -Seconds 1}
 return [int](Get-Content "$Directory/exit_code.txt" -Raw).Trim()
}
function Test-IsolatedF3Failure([string]$Stage,[string]$Evidence){
 if($Stage -notin @('pack','project-version')){return $false}
 if($Evidence -match '(?i)CUDA|out of memory|WinError\s*(1455|112)|device-side|access violation|fatal python|checksum|corrupt|digest|sha.?256|sidecar|image.*ID|official.*ZIP|data.*integrity'){return $false}
 return $true
}
if($Mode -eq 'Start'){
 $active=Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
 if($active -and $active.State -eq 'Running'){throw 'Night controller is already running'}
 New-Item -ItemType Directory -Path $job | Out-Null
 $TestZip=(Get-Item -LiteralPath $TestZip).FullName
 if($IncludeYOLO26){
  $r=ProcessStage 'yolo26-admission' $py @('r8_yolo26_gate.py','admit','--smoke-job-dir',"runs/val/mmd-r8-yolo26-smoke/job-$YOLO26SmokeJobId",'--weights-sha256',$WeightsSha256)
  if($r.Code -ne 0){throw 'YOLO26 has not passed smoke/mapping admission. Omit -IncludeYOLO26 to run original E1/F3 independently.'}
 }
 $arg='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -JobId {1} -TestZip "{2}"' -f $PSCommandPath,$JobId,$TestZip
 if($IncludeYOLO26){$arg+=" -IncludeYOLO26 -WeightsSha256 $WeightsSha256 -YOLO26SmokeJobId $YOLO26SmokeJobId"}
 $action=New-ScheduledTaskAction -Execute $engine -Argument $arg -WorkingDirectory $PSScriptRoot
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
 Set-Content $pointer -Value $JobId
 Start-ScheduledTask -TaskName $task
 "R8 night started: $JobId; logs: $job; final exit: $job/exit_code.txt";exit 0
}
$code=1;$e1Id=$null;$f3Id=$null;$f3Failed=$false;$owned=$false;$awake=$false
$mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
try{
 # E1's unchanged launcher verifies both registered CUDA smoke markers before training.
 $r=LauncherStage 'e1-launch' @('-NoProfile','-ExecutionPolicy','Bypass','-File','run_mmd_r8_e1_windows.ps1','-Mode','Train')
 if($r.Code -ne 0){throw 'E1 launch/admission failed'}
 $e1Dir=(Get-Content 'runs/val/mmd-r8-e1-jobs/current-job.txt' -Raw).Trim();$e1Id=Split-Path $e1Dir -Leaf;$e1Id=$e1Id -replace '^job-',''
 Publish 'e1-running'
 if((Wait-ChildJob $e1Dir 'MMD-R8-E1-Full-R0-full' 'run_mmd_r8_e1_windows.ps1' $e1Id) -ne 0){throw 'E1 queue did not finish successfully; inspect its original queue/health records'}
 $r=LauncherStage 'f3-launch' @('-NoProfile','-ExecutionPolicy','Bypass','-File','run_mmd_r8_f3_windows.ps1','-Mode','Start','-E1JobId',$e1Id,'-TestZip',$TestZip)
 if($r.Code -ne 0){throw 'F3 launch failed before a classified workload stage'}
 $f3Id=(Get-Content 'runs/val/mmd-r8-f3/current-job.txt' -Raw).Trim();$f3Dir="runs/val/mmd-r8-f3/job-$f3Id"
 Publish 'f3-running'
 $f3Code=Wait-ChildJob $f3Dir 'MMD-R8-F3' 'run_mmd_r8_f3_windows.ps1' $f3Id
 if($f3Code -ne 0){
  $f3Failed=$true;$failedStage='';$evidence=''
  foreach($phase in @('preflight','collect','pack','verify','project-version')){
   if((Test-Path "$f3Dir/$phase/exit_code.txt") -and [int](Get-Content "$f3Dir/$phase/exit_code.txt" -Raw) -ne 0){
    $failedStage=$phase;$evidence=(Get-Content "$f3Dir/$phase/stderr.log" -Raw);break
   }
  }
  if(!$IncludeYOLO26 -or !(Test-IsolatedF3Failure $failedStage $evidence)){throw "F3 failure requires stop/integrity review: $failedStage"}
  @{stage=$failedStage;exit_code=$f3Code;decision='continue admitted YOLO26 after fresh health/preflight';evidence=$evidence} | ConvertTo-Json -Depth 5 | Set-Content "$job/f3-isolated-failure.json"
 }
 if($IncludeYOLO26){
  try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
  if(!$owned){throw 'Another workload took the shared GPU lock'}
  $gpuPids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object {$_ -match '^\s*\d+\s*$'} | ForEach-Object {[int]$_})
  $gpuBusy=@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object {$_.Id -in $gpuPids})
  if($gpuBusy.Count){throw 'Another Python GPU workload is active'}
  $yBaseline=Get-R5AResourceHealth -CudaProbe -PythonPath $py -WorkingDirectory $PSScriptRoot -LogDirectory "$job/yolo26-health"
  $yBaseline | ConvertTo-Json -Depth 6 | Set-Content "$job/yolo26-health.json"
  if(!$yBaseline.Ok){throw "Shared environment is unhealthy: $($yBaseline.Reason)"}
  Add-Type -Name Power -Namespace MmdR8Night -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
  if([MmdR8Night.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Failed to prevent sleep'};$awake=$true
  $base=@('--name',$yName,'--weights-sha256',$WeightsSha256,'--stop-file',$stop)
  $r=ProcessStage 'yolo26-admission-recheck' $py @('r8_yolo26_gate.py','admit','--smoke-job-dir',"runs/val/mmd-r8-yolo26-smoke/job-$YOLO26SmokeJobId",'--weights-sha256',$WeightsSha256)
  if($r.Code -ne 0){throw 'YOLO26 code/weights changed after night admission'}
  $r=ProcessStage 'yolo26-preflight' $py (@('r8_yolo26.py','preflight')+$base)
  if($r.Code -ne 0){throw 'YOLO26 fresh preflight failed after F3'}
  $queue=Invoke-R5AQueue -Experiments @('YOLO26s') -Estimates @{'YOLO26s'=5.0} -ExpectedEpochs 150 -Clock {[DateTimeOffset]::UtcNow.ToUnixTimeSeconds()} -ShouldStop {Test-Path $stop} -Publish {
   param($snapshot);$snapshot | ConvertTo-Json -Depth 10 | Set-Content "$job/yolo26-queue.json"
  } -Run {
   param($id,$attempt,$checkpoint)
   $argsFit=@('r8_yolo26.py','fit')+$base;if($checkpoint){$argsFit+='--resume'}
   $label="yolo26-train-attempt-$($attempt+1)";$r=ProcessStage $label $py $argsFit
   $marker="runs/rgbdt/$yName/r8_yolo26_complete.json";$complete=$false
   if($r.Code -eq 0 -and (Test-Path $marker)){
    $m=Get-Content $marker -Raw | ConvertFrom-Json
    $complete=$m.run -eq $yName -and $m.completed_epochs -eq 150 -and $m.initial_weights_sha256 -eq $WeightsSha256 -and $m.checkpoint_sha256 -eq (Get-FileHash "runs/rgbdt/$yName/weights/last.pt" -Algorithm SHA256).Hash.ToLowerInvariant()
   }
   return @{Code=$r.Code;Complete=$complete;CleanupOk=$r.CleanupOk;EvidenceText=(Get-Content "$job/$label/stderr.log" -Raw);LogDir="$job/$label";FailedEpoch=$null;RollingEpochSeconds=0}
  } -Health {
   param($id,$failure)
   return Wait-R5AResourceRecovery -PythonPath $py -WorkingDirectory $PSScriptRoot -Baseline $yBaseline -CudaProbe:($failure.Classification -in @('CUDA_OOM','NATIVE_CRASH','GPU_UNAVAILABLE')) -LogDirectory "$job/yolo26-recovery" -ShouldStop {Test-Path $stop}
  } -Inspect {
   param($id,$attempt)
   $r=ProcessStage 'yolo26-checkpoint-recovery' $py (@('r8_yolo26.py','inspect')+$base)
   if($r.Code -ne 0){return @{Valid=$false;Reason='CPU checkpoint admission failed'}}
   $line=Select-String -Path "$job/yolo26-checkpoint-recovery/stdout.log" -Pattern '^R8_YOLO26_CHECKPOINT ' | Select-Object -Last 1 -ExpandProperty Line
   $c=$line.Substring('R8_YOLO26_CHECKPOINT '.Length) | ConvertFrom-Json
   return @{Valid=$true;CompletedEpochs=$c.completed_epochs;Path=$c.path}
  }
  if($queue.Code -ne 0){throw 'YOLO26 formal queue failed; original attempts and checkpoints preserved'}
  $r=ProcessStage 'yolo26-collect' $py (@('r8_yolo26.py','collect','--output',"$job/yolo26-candidates")+$base)
  if($r.Code -ne 0){throw 'YOLO26 candidate export failed'}
  # CPU scoring releases the GPU lock before bootstrap.
  $mutex.ReleaseMutex();$owned=$false
  $r=ProcessStage 'yolo26-score' $py @('r8_yolo26_eval.py','--run-name',$yName,'--weights-sha256',$WeightsSha256,'--candidate-dir',"$job/yolo26-candidates",'--output',"$job/yolo26-comparison.json")
  if($r.Code -ne 0){throw 'YOLO26 CPU evaluation failed; candidate export remains valid'}
 }
 $code=if($f3Failed){1}else{0}
}catch{$_ | Out-String | Set-Content "$job/failure.txt";if(Test-Path $stop){$code=75}}
finally{
 Publish $(if($code -eq 0){'completed'}elseif($f3Failed -and !(Test-Path "$job/failure.txt")){'completed-with-f3-packaging-failure'}else{'failed'})
 Set-Content "$job/exit_code.txt" -Value $code -Encoding ascii
 if($awake){[void][MmdR8Night.Power]::SetThreadExecutionState(2147483648)}
 if($owned){$mutex.ReleaseMutex()};$mutex.Dispose()
}
"R8 night final exit code: $code; logs: $job";exit $code
