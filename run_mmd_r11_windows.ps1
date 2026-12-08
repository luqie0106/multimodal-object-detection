#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Setup','Finalize','Prepare','RTViews','IRSmoke','IRTrain','DEIMSmoke','DEIMTrain','Queue','Status','Stop','Run')][string]$Mode,
 [ValidateSet('Setup','Finalize','Prepare','RTViews','IRSmoke','IRTrain','DEIMSmoke','DEIMTrain','Queue')][string]$Kind,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
 [ValidatePattern('^(?:\d{8}-\d{6})?$')][string]$AfterR10JobId,
 [ValidatePattern('^(?:[LMS]-1024-b[12](-a2)?)?$')][string]$Profile,
 [switch]$Resume
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$repo=$PSScriptRoot
$fusion='C:\Users\96451\.conda\envs\fusion\python.exe'
$deim=Join-Path $repo '.r11-envs/deim/Scripts/python.exe'
$root='runs/val/mmd-r11-jobs';$pointer="$root/current-job.txt"
$sourceRoot='runs/val/mmd-r10-rtdetr-full-jobs'
$irData='runs/data/r11-ir-uint8/Train2000'
$files=@('run_mmd_r11_windows.ps1','r11_deim.py','r11_deim_runtime.py','r11_deim_setup.py','r12_deim_transforms.py',
 'r11_ir.py','r11_rt_views.py','r11_candidate_eval.py','mmd_r11_deim.json','mmd_r11_ir.json',
 'mmd_r11_rt_views.json','train_bt.py','r5a_windows_queue.ps1','r5a_windows_process.ps1')
function CodeIdentity {
 $joined=($files | ForEach-Object { "$_=$((Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash)" }) -join "`n"
 return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($joined)))
}
if(!$JobId -and $Mode -in @('Status','Stop') -and (Test-Path $pointer)){$JobId=(Get-Content $pointer -Raw).Trim()}
if(!$JobId -and $Mode -notin @('Run','Status','Stop')){$JobId=Get-Date -Format 'yyyyMMdd-HHmmss'}
if(!$JobId){throw 'Provide the job ID'}
$job="$root/job-$JobId";$stopFile="$job/stop.requested"
if($Mode -eq 'Status'){
 Get-Content "$job/status.json"
 if(Test-Path "$job/exit_code.txt"){ "Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())" }
 "Logs: $job";exit 0
}
if($Mode -eq 'Stop'){
 if(!(Test-Path $job)){throw 'Unknown R11 job'}
 Set-Content $stopFile stop -Encoding ascii
 "Cooperative stop requested: $stopFile";exit 0
}
if($Mode -ne 'Run'){
 if($Resume -and $Mode -notin @('IRTrain','DEIMTrain','Queue')){throw 'Resume is only supported for formal stages or Queue'}
 $task="WAIT-R11-$Mode"
 $active=Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
 if($active -and $active.State -eq 'Running'){throw 'This R11 task is already running'}
 if($Resume){
  $old=Get-Content "$job/plan.json" -Raw | ConvertFrom-Json
  if($old.kind -ne $Mode -or $old.code_identity -ne (CodeIdentity)){throw 'Resume kind/source identity differs from the saved plan'}
  $AfterR10JobId=[string]$old.after_r10_job_id;$Profile=[string]$old.profile
  if(Test-Path $stopFile){Remove-Item -LiteralPath $stopFile}
 }else{
  if(Test-Path $job){throw 'Use a fresh JobId or explicitly resume this job'}
  if($Mode -notin @('Setup','Finalize','Prepare')){
   if(!$AfterR10JobId){$AfterR10JobId=(Get-Content "$sourceRoot/current-job.txt" -Raw).Trim()}
   $source=Get-Content "$sourceRoot/job-$AfterR10JobId/status.json" -Raw | ConvertFrom-Json
   if($source.kind -ne 'Train'){throw 'R11 requires an explicit RTfull formal Train job dependency, not a Smoke job'}
  }
  New-Item -ItemType Directory -Path $job | Out-Null
  @{job_id=$JobId;kind=$Mode;after_r10_job_id=$AfterR10JobId;profile=$Profile;code_identity=(CodeIdentity)} | ConvertTo-Json | Set-Content "$job/plan.json"
 }
 $engine=(Get-Process -Id $PID).Path
 $arguments='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -Kind {1} -JobId {2}' -f $PSCommandPath,$Mode,$JobId
 if($Resume){$arguments+=' -Resume'}
 $action=New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
 Set-Content $pointer $JobId
 Start-ScheduledTask -TaskName $task
 "R11 task started: $Mode / $JobId; logs: $job; final exit: $job/exit_code.txt";exit 0
}
$stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
$code=1;$owned=$false;$awake=$false;$detail='';$lastFailure=$null;$mutex=$null
function Publish([string]$state,[string]$stage=''){
 @{state=$state;stage=$stage;kind=$Kind;job_id=$JobId;after_r10_job_id=$AfterR10JobId;detail=$detail;logs=$job} | ConvertTo-Json | Set-Content "$job/status.json"
}
function CheckStop {if(Test-Path $stopFile){$script:code=75;throw 'User requested cooperative stop'}}
function Stage([string]$label,[string]$py,[string[]]$arguments,[int]$expected=0){
 CheckStop
 if($Resume -and $stages.ContainsKey($label) -and $stages[$label].success){return $stages[$label]}
 $dir="$job/$label-$stamp";New-Item -ItemType Directory -Path $dir | Out-Null
 Publish 'running' $label
 $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs $arguments -WorkingDirectory $repo -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 30 -OnPoll {
  if($owned){
   $h=Get-R5AResourceHealth -WorkingDirectory $repo
   [pscustomobject]@{utc=$h.sampled_utc;commit_percent=$h.commit_percent;gpu=$h.gpu_query -join ' | '} | Export-Csv "$dir/telemetry.csv" -NoTypeInformation -Append
  }
 }
 Set-Content "$dir/exit_code.txt" $r.Code -Encoding ascii
 $r | ConvertTo-Json -Depth 6 | Set-Content "$dir/process.json"
 $record=@{code=$r.Code;success=($r.Code -eq $expected -and $r.CleanupOk);dir=$dir}
 $stages[$label]=$record;$stages | ConvertTo-Json -Depth 8 | Set-Content "$job/stages.json"
 if(!$record.success){
  $text=(Get-Content "$dir/stderr.log" -Tail 100) -join "`n"
  $script:lastFailure=Get-R5AFailure $r.Code $text
  if(!$r.CleanupOk){$script:lastFailure=@{Classification='PROCESS_CLEANUP_FAILED'}}
  $script:code=if($r.Code -eq 0){80}else{$r.Code}
  throw "Stage $label exited $($r.Code), expected $expected; $($script:lastFailure.Classification)"
 }
 return $record
}
function Checkpoint([string]$label,[string]$family,[string]$name,[string]$profile='', [switch]$Complete){
 $argsInspect=@("r11_$family.py",'inspect','--name',$name)
 if($family -eq 'ir'){$argsInspect+=@('--dataset',$irData);$py=$fusion;$prefix='R11_IR_CHECKPOINT '}
 else{$argsInspect+=@('--profile',$profile);$py=$deim;$prefix='R11_DEIM_CHECKPOINT '}
 if($Complete){$argsInspect+='--complete'}
 $record=Stage $label $py $argsInspect
 $line=Select-String -LiteralPath "$($record.dir)/stdout.log" -Pattern "^$prefix" | Select-Object -Last 1 -ExpandProperty Line
 return $line.Substring($prefix.Length) | ConvertFrom-Json
}
function Identity([string]$family,[string]$profile=''){
 $data=if($family -eq 'ir'){"$irData/r11_ir_dataset.json"}else{'runs/data/mmd-r11-coco/manifest.json'}
 $weights=if($family -eq 'ir'){'weights/pretrained/yolo11s.pt'}else{'weights/pretrained/deim/registry.json'}
 return "$(CodeIdentity):$($profile):$((Get-FileHash $data -Algorithm SHA256).Hash):$((Get-FileHash $weights -Algorithm SHA256).Hash)"
}
function Smoke([string]$family,[string]$profile=''){
 if($Kind -eq 'Queue' -and $family -eq 'ir'){
  $prior=if(Test-Path "$job/ir-admission.json"){"$job/ir-admission.json"}else{"$root/ir-admission.json"}
  if(Test-Path $prior){
   $accepted=Get-Content $prior -Raw | ConvertFrom-Json
   if($accepted.identity -eq (Identity 'ir')){
    if($prior -ne "$job/ir-admission.json"){Copy-Item $prior "$job/ir-admission.json"}
    return $accepted
   }
  }
 }
 $tag=if($family -eq 'ir'){'ir'}else{"deim-$profile"}
 $name="mmd-r11-$tag-$JobId-smoke"
 $py=if($family -eq 'ir'){$fusion}else{$deim}
 $base=@("r11_$family.py",'fit','--name',$name,'--stop-file',$stopFile)
 if($family -eq 'ir'){$base+=@('--dataset',$irData)}else{$base+=@('--profile',$profile)}
 $null=Stage "$tag-smoke1" $py ($base+@('--interrupt-after-epoch','1')) 75
 $one=Checkpoint "$tag-check1" $family $name $profile
 $null=Stage "$tag-smoke2" $py ($base+@('--resume','--interrupt-after-epoch','2')) 75
 $two=Checkpoint "$tag-check2" $family $name $profile
 if($one.completed_epochs -ne 1 -or $two.completed_epochs -ne 2 -or $two.elapsed_seconds -le $one.elapsed_seconds){throw 'Resume did not advance the committed epoch and elapsed time'}
 $u1=if($family -eq 'ir'){$one.updates}else{$one.ema_updates}
 $u2=if($family -eq 'ir'){$two.updates}else{$two.ema_updates}
 if($u2 -le $u1){throw 'Smoke optimizer/EMA progress did not advance'}
 $o1=if($family -eq 'ir'){$one.optimizer_updates}else{$one.optimizer_steps_max}
 $o2=if($family -eq 'ir'){$two.optimizer_updates}else{$two.optimizer_steps_max}
 if($o2 -le $o1){throw 'No applied optimizer progress across the resumed epoch'}
 if($family -eq 'deim' -and [Math]::Max($one.peak_reserved_mib,$two.peak_reserved_mib) -gt $two.device_total_mib-512){
  $script:lastFailure=@{Classification='MEMORY_HEADROOM'};throw 'Smoke lacks registered 512MiB reserved-memory headroom'
 }
 $out="$job/$tag-preview"
 $argsCollect=@("r11_$family.py",'collect','--name',$name,'--output',$out,'--smoke-preview','--stop-file',$stopFile)
 if($family -eq 'ir'){$argsCollect+=@('--dataset',$irData)}else{$argsCollect+=@('--profile',$profile)}
 $null=Stage "$tag-preview" $py $argsCollect
 $report=Get-Content "$out/report.json" -Raw | ConvertFrom-Json
 if($report.images -ne 24 -or $report.checkpoint_sha256 -ne $two.checkpoint_sha256){throw '24-image preview does not match the resumed smoke checkpoint'}
 $marker=@{identity=(Identity $family $profile);profile=$profile;run=$name;checkpoint=$two;preview=$report;job_id=$JobId}
 $marker | ConvertTo-Json -Depth 12 | Set-Content "$root/$family-admission.json"
 $marker | ConvertTo-Json -Depth 12 | Set-Content "$job/$family-admission.json"
 return $marker
}
function Formal([string]$family){
 if(!(Test-Path "$job/$family-admission.json")){Copy-Item "$root/$family-admission.json" "$job/$family-admission.json"}
 $marker=Get-Content "$job/$family-admission.json" -Raw | ConvertFrom-Json
 $profile=$marker.profile
 if($marker.identity -ne (Identity $family $profile)){throw 'Formal training requires a matching real CUDA save/resume/export Smoke'}
 $tag=if($family -eq 'ir'){'ir'}else{"deim-$profile"};$name="mmd-r11-$tag-$JobId-train"
 $py=if($family -eq 'ir'){$fusion}else{$deim}
 $argsFit=@("r11_$family.py",'fit','--name',$name,'--stop-file',$stopFile)
 if($family -eq 'ir'){$argsFit+=@('--dataset',$irData)}else{$argsFit+=@('--profile',$profile)}
 $completion=if($family -eq 'ir'){"runs/rgbdt/$name/r11_ir_complete.json"}else{"runs/rgbdt/$name/complete.json"}
 $completed=$Resume -and (Test-Path $completion)
 if($completed){$null=Checkpoint "$tag-already-complete" $family $name $profile -Complete}
 if($Resume -and !$completed){$null=Checkpoint "$tag-before-resume" $family $name $profile;$argsFit+='--resume'}
 try{if(!$completed){$null=Stage "$tag-train" $py $argsFit}}
 catch{
  if(!$lastFailure -or $lastFailure.Classification -notin @('CUDA_OOM','COMMIT_EXHAUSTED','NATIVE_CRASH','GPU_UNAVAILABLE')){throw}
  $health=Wait-R5AResourceRecovery -Baseline $baseline -CudaProbe -PythonPath $fusion -WorkingDirectory $repo -LogDirectory "$job/$tag-recovery" -ShouldStop {Test-Path $stopFile}
  if(!$health.Ok){throw 'Shared resource health did not recover'}
  $null=Checkpoint "$tag-recovery-check" $family $name $profile
  if($argsFit -notcontains '--resume'){$argsFit+='--resume'}
  $null=Stage "$tag-train-recovery" $py $argsFit
 }
 $null=Checkpoint "$tag-complete" $family $name $profile -Complete
 $out="$job/$tag-candidates"
 $argsCollect=@("r11_$family.py",'collect','--name',$name,'--output',$out,'--stop-file',$stopFile)
 if($family -eq 'ir'){$argsCollect+=@('--dataset',$irData)}else{$argsCollect+=@('--profile',$profile)}
 $null=Stage "$tag-collect" $py $argsCollect
 $null=Stage "$tag-score" $fusion @('r11_candidate_eval.py','--candidate-dir',$out,'--output',"$job/$tag-score",'--candidate-family',$family,'--stop-file',$stopFile)
 if($family -eq 'deim'){
  $null=Stage "$tag-native-score" $fusion @('r11_candidate_eval.py','--candidate-dir',"$out/native",'--output',"$job/$tag-native-score",'--candidate-family','deim','--stop-file',$stopFile)
 }
}
try{
 Publish 'initializing'
 . "$PSScriptRoot/r5a_windows_process.ps1"
 . "$PSScriptRoot/r5a_windows_queue.ps1"
 $plan=Get-Content "$job/plan.json" -Raw | ConvertFrom-Json
 if($plan.code_identity -ne (CodeIdentity)){throw 'Source changed between scheduling and execution'}
 if($plan.job_id -ne $JobId -or $plan.kind -ne $Kind){throw 'Run parameters differ from saved plan'}
 $AfterR10JobId=[string]$plan.after_r10_job_id;$Profile=[string]$plan.profile
 if($Kind -notin @('Setup','Finalize','Prepare') -and !$AfterR10JobId){throw 'GPU stages require an RTfull Train job dependency'}
 $stages=if($Resume -and (Test-Path "$job/stages.json")){Get-Content "$job/stages.json" -Raw | ConvertFrom-Json -AsHashtable}else{@{}}
 $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
 if($Kind -eq 'Setup'){$null=Stage 'deim-setup' $fusion @('r11_deim_setup.py','setup','--output',"$job/environment")}
 elseif($Kind -eq 'Finalize'){$null=Stage 'deim-finalize' $fusion @('r11_deim_setup.py','finalize','--output',"$job/environment")}
 elseif($Kind -eq 'Prepare'){
  $null=Stage 'deim-coco-prepare' $fusion @('r11_deim.py','prepare')
 }else{
  Publish 'waiting-for-RTfull'
  while(!(Test-Path "$sourceRoot/job-$AfterR10JobId/exit_code.txt")){CheckStop;Start-Sleep -Seconds 30}
  if((Get-Content "$sourceRoot/job-$AfterR10JobId/exit_code.txt" -Raw).Trim() -ne '0'){throw 'RTfull dependency did not complete successfully; review its original job, which R11 will not change'}
  try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
  if(!$owned){throw 'Another workload holds the shared GPU lock'}
  $pids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object {$_ -match '^\s*\d+\s*$'} | ForEach-Object{[int]$_})
  $busy=@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object{$_.Id -in $pids})
  if($busy.Count){throw 'An existing CUDA Python process is active; R11 will not stop it'}
  $baseline=Get-R5AResourceHealth -WorkingDirectory $repo
  if(!$baseline.Ok){throw "Unhealthy GPU/commit baseline: $($baseline.Reason)"}
  Add-Type -Name Power -Namespace MmdR11 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
  if([MmdR11.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Failed to prevent idle sleep'};$awake=$true
  if($Kind -in @('RTViews','Queue')){
   $null=Stage 'rt-views-collect' $fusion @('r11_rt_views.py','collect','--output',"$job/rt-views",'--stop-file',$stopFile)
   $null=Stage 'rt-views-score' $fusion @('r11_rt_views.py','score','--output',"$job/rt-views",'--stop-file',$stopFile)
  }
  if($Kind -in @('DEIMSmoke','Queue')){
   $admitted=$false
   if($Kind -eq 'Queue'){
    $prior=if(Test-Path "$job/deim-admission.json"){"$job/deim-admission.json"}else{"$root/deim-admission.json"}
    if(Test-Path $prior){
     $accepted=Get-Content $prior -Raw | ConvertFrom-Json
     if($accepted.identity -eq (Identity 'deim' $accepted.profile)){
      if($prior -ne "$job/deim-admission.json"){Copy-Item $prior "$job/deim-admission.json"}
      $admitted=$true
     }
    }
   }
   $profiles=if($Profile){@($Profile)}else{@((Get-Content 'mmd_r11_deim.json' -Raw | ConvertFrom-Json).smoke_profiles.id)}
   foreach($p in $profiles){
    if($admitted){break}
    $lastFailure=$null
    try{$null=Stage "deim-$p-preflight" $deim @('r11_deim.py','preflight','--profile',$p);$null=Smoke 'deim' $p;$admitted=$true;break}
    catch{if(!$lastFailure -or $lastFailure.Classification -notin @('CUDA_OOM','MEMORY_HEADROOM')){throw};Publish 'next-smoke-profile' $p}
   }
   if(!$admitted){throw 'No 1024 profile passed the finite CUDA smoke/headroom gate; no architecture-wide negative claim'}
  }
  if($Kind -in @('DEIMTrain','Queue')){Formal 'deim'}
  if($Kind -eq 'IRSmoke'){$null=Smoke 'ir'}
  if($Kind -eq 'IRTrain'){Formal 'ir'}
 }
 $code=0
}catch{$detail=$_.Exception.Message;if(Test-Path $stopFile){$code=75}elseif($code -in @(0,1)){$code=80};($_ | Format-List * -Force | Out-String) + "`n" + $_.ScriptStackTrace | Set-Content "$job/failure-$stamp.txt"}
finally{
 if($awake){[void][MmdR11.Power]::SetThreadExecutionState(2147483648)}
 if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}
 Set-Content "$job/exit_code.txt" $code -Encoding ascii
 Publish $(if($code -eq 0){'completed'}elseif($code -eq 75){'stopped'}else{'failed'})
}
exit $code
