# R12 DEIM + RF-DETR Windows runner. Frozen R11 model/training recipes are reused.
#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('RFSetup','RFWeights','Prepare','DEIMOnly','RFOnly','RFSmoke','DEIMSmoke','Admit','Queue','Status','Stop','Run')][string]$Mode,
 [ValidateSet('RFSetup','RFWeights','Prepare','DEIMOnly','RFOnly','RFSmoke','DEIMSmoke','Admit','Queue')][string]$Kind,
 [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
 [ValidatePattern('^(?:\d{8}-\d{6})?$')][string]$AfterR10JobId,
 [ValidatePattern('^(?:[LMS]-1024-b[12](-a2)?)?$')][string]$Profile,
 [string]$RfProfile,
 [switch]$Resume,
 [switch]$AutoAdmit
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$repo=$PSScriptRoot
$fusion='C:\Users\96451\.conda\envs\fusion\python.exe'
$deim=Join-Path $repo '.r11-envs/deim/Scripts/python.exe'
$rf=Join-Path $repo '.r12-envs/rfdetr/Scripts/python.exe'
$root='runs/val/mmd-r12-jobs';$pointer="$root/current-job.txt"
$sourceRoot='runs/val/mmd-r10-rtdetr-full-jobs'
$rfData='runs/data/mmd-r12-rf/manifest.json'
$rfWeights='weights/pretrained/rfdetr/registry.json'
$rfCompliance='weights/pretrained/rfdetr/compliance.json'
$rfEnvironment='.r12-envs/rfdetr/environment.json'
$deimFiles=@('r11_deim.py','r11_deim_setup.py','r11_deim_runtime.py','r12_deim_transforms.py','mmd_r11_deim.json','train_bt.py')
$rfFiles=@('r12_rfdetr.py','r12_rf_runtime.py','mmd_r12_rfdetr.json','mmd_r12_rf_source.json')
$commonFiles=@('run_mmd_r12_windows.ps1','r12_preflight.py','r12_rf_setup.py','r12_local_weights.py','r11_candidate_eval.py','r12_candidate_eval.py','r11_rt_views.py','mmd_r11_rt_views.json','r5a_windows_queue.ps1','r5a_windows_process.ps1')
function CodeIdentity {
 $all=@($commonFiles)+$deimFiles+$rfFiles
 $joined=($all | ForEach-Object { if(Test-Path -LiteralPath $_){"$_=$((Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash)"}else{"$_=MISSING"} }) -join "`n"
 return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($joined)))
}
function RfCompliance {
 if(!(Test-Path -LiteralPath $rfCompliance)){throw 'RF-DETR is gated: compliance.json is missing.'}
 $c=Get-Content -LiteralPath $rfCompliance -Raw | ConvertFrom-Json
 if($c.approved -ne $true -or !$c.evidence -or [string]::IsNullOrWhiteSpace([string]$c.evidence)){throw 'RF-DETR is gated: compliance approval and nonempty evidence are required.'}
 if($c.lineage -ne 'DINOv2 LVD-142M + official COCO'){throw 'RF compliance must cover DINOv2 LVD-142M and official COCO'}
 return $c
}
if(!$JobId -and $Mode -in @('Status','Stop') -and (Test-Path $pointer)){$JobId=(Get-Content $pointer -Raw).Trim()}
if(!$JobId -and $Mode -notin @('Run','Status','Stop')){$JobId=Get-Date -Format 'yyyyMMdd-HHmmss'}
if(!$JobId){throw 'Provide the job ID'}
$job="$root/job-$JobId";$stopFile="$job/stop.requested"
if($Mode -eq 'Status'){
 Get-Content "$job/status.json" -ErrorAction SilentlyContinue
 if(Test-Path "$job/exit_code.txt"){"Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())"}
 "Logs: $job";exit 0
}
if($Mode -eq 'Stop'){
 if(!(Test-Path $job)){throw 'Unknown R12 job'}
 Set-Content $stopFile stop -Encoding ascii;"Cooperative stop requested: $stopFile";exit 0
}
if($Mode -ne 'Run'){
 if($Resume -and $Mode -notin @('Queue','RFOnly','DEIMOnly')){throw 'Resume is supported only for Queue, RFOnly or DEIMOnly'}
 $task='WAIT-R12-'+$Mode
 $active=Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
 if($active -and $active.State -eq 'Running'){throw 'This R12 task is already running'}
 if($Resume){
  $old=Get-Content "$job/plan.json" -Raw | ConvertFrom-Json
  if($old.kind -ne $Mode -or $old.code_identity -ne (CodeIdentity)){throw 'Resume kind/source identity differs from the saved plan'}
  $AfterR10JobId=[string]$old.after_r10_job_id;$Profile=[string]$old.profile;$RfProfile=[string]$old.rf_profile;$AutoAdmit=[bool]$old.auto_admit
  if(Test-Path $stopFile){Remove-Item -LiteralPath $stopFile}
 }else{
  if(Test-Path $job){throw 'Use a fresh JobId or explicitly resume this job'}
  if($Mode -notin @('RFSetup','RFWeights','Prepare')){
   if(!$AfterR10JobId){$AfterR10JobId=(Get-Content "$sourceRoot/current-job.txt" -Raw).Trim()}
   $source=Get-Content "$sourceRoot/job-$AfterR10JobId/status.json" -Raw | ConvertFrom-Json
   if($source.kind -ne 'Train'){throw 'R12 requires an RTfull formal Train dependency'}
  }
  if($Mode -in @('RFOnly','RFSmoke','Admit','Queue')){[void](RfCompliance)}
  New-Item -ItemType Directory -Path $job -Force | Out-Null
  if($RfProfile){$known=@((Get-Content 'mmd_r12_rfdetr.json' -Raw | ConvertFrom-Json).smoke_profiles.id);if($RfProfile -notin $known){throw 'Unknown RF-DETR smoke profile'}}
  @{job_id=$JobId;kind=$Mode;after_r10_job_id=$AfterR10JobId;profile=$Profile;rf_profile=$RfProfile;auto_admit=[bool]$AutoAdmit;code_identity=(CodeIdentity)} | ConvertTo-Json | Set-Content "$job/plan.json"
 }
 $engine=(Get-Process -Id $PID).Path
 $arguments='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -Kind {1} -JobId {2}' -f $PSCommandPath,$Mode,$JobId
 if($Resume){$arguments+=' -Resume'}
 if($RfProfile){$arguments+=' -RfProfile "{0}"' -f $RfProfile}
 $action=New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
 Set-Content $pointer $JobId
 Start-ScheduledTask -TaskName $task
 "R12 task started: $Mode / $JobId; logs: $job; final exit: $job/exit_code.txt";exit 0
}
$stamp=Get-Date -Format 'yyyyMMdd-HHmmss';$code=1;$owned=$false;$awake=$false;$detail='';$lastFailure=$null;$mutex=$null;$queueFailures=$false;$deimBlocked=$false;$rfBlocked=$false;$failures=[Collections.Generic.List[object]]::new();$completedFamilies=[Collections.Generic.List[string]]::new()
function Publish([string]$state,[string]$stage=''){
 @{state=$state;stage=$stage;kind=$Kind;job_id=$JobId;after_r10_job_id=$AfterR10JobId;detail=$detail;logs=$job} | ConvertTo-Json | Set-Content "$job/status.json"
}
function CheckStop {if(Test-Path $stopFile){$script:code=75;throw 'User requested cooperative stop'}}
function Stage([string]$label,[string]$py,[string[]]$arguments,[int]$expected=0){
 CheckStop
 if($Resume -and $label -notlike '*cpu-preflight' -and $stages.ContainsKey($label) -and $stages[$label].success){return $stages[$label]}
 $dir="$job/$label-$stamp";New-Item -ItemType Directory -Path $dir -Force | Out-Null;Publish 'running' $label
 $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs $arguments -WorkingDirectory $repo -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 30 -OnPoll {
  if($owned){$h=Get-R5AResourceHealth -WorkingDirectory $repo;[pscustomobject]@{utc=$h.sampled_utc;commit_percent=$h.commit_percent;gpu=$h.gpu_query -join ' | '} | Export-Csv "$dir/telemetry.csv" -NoTypeInformation -Append}
 }
 Set-Content "$dir/exit_code.txt" $r.Code -Encoding ascii;$r | ConvertTo-Json -Depth 6 | Set-Content "$dir/process.json"
 $record=@{code=$r.Code;success=($r.Code -eq $expected -and $r.CleanupOk);dir=$dir};$stages[$label]=$record;$stages | ConvertTo-Json -Depth 8 | Set-Content "$job/stages.json"
 if(!$record.success){$text=(Get-Content "$dir/stderr.log" -Tail 100) -join "`n";$script:lastFailure=Get-R5AFailure $r.Code $text;if(!$r.CleanupOk){$script:lastFailure=@{Classification='PROCESS_CLEANUP_FAILED'}};$script:code=if($r.Code -eq 0){80}else{$r.Code};throw "Stage $label exited $($r.Code); $($script:lastFailure.Classification)"}
 return $record
}
function R11Identity([string]$p){
 $legacy=@('run_mmd_r11_windows.ps1','r11_deim.py','r11_deim_runtime.py','r11_deim_setup.py','r12_deim_transforms.py','r11_ir.py','r11_rt_views.py','r11_candidate_eval.py','mmd_r11_deim.json','mmd_r11_ir.json','mmd_r11_rt_views.json','train_bt.py','r5a_windows_queue.ps1','r5a_windows_process.ps1')
 $joined=($legacy | ForEach-Object {"$_=$((Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash)"}) -join "`n"
 $ci=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($joined)))
 return "$ci`:$p`:$((Get-FileHash 'runs/data/mmd-r11-coco/manifest.json' -Algorithm SHA256).Hash)`:$((Get-FileHash 'weights/pretrained/deim/registry.json' -Algorithm SHA256).Hash)"
}
function Identity([string]$family,[string]$p=''){
 if($family -eq 'deim'){$data='runs/data/mmd-r11-coco/manifest.json';$weights='weights/pretrained/deim/registry.json';$extras=@()}
 else{$data=$rfData;$weights=$rfWeights;$extras=@($rfEnvironment,$rfCompliance)}
 $parts=@((CodeIdentity),$p,(Get-FileHash $data -Algorithm SHA256).Hash,(Get-FileHash $weights -Algorithm SHA256).Hash)
 foreach($f in $extras){if(!(Test-Path $f)){throw "Required identity input missing: $f"};$parts+=(Get-FileHash $f -Algorithm SHA256).Hash}
 return ($parts -join ':')
}
function Checkpoint([string]$family,[string]$name,[string]$p,[switch]$Complete){
 if($family -eq 'deim'){$py=$deim;$runner='r11_deim.py';$prefix='R11_DEIM_CHECKPOINT '}
 else{$py=$rf;$runner='r12_rfdetr.py';$prefix='R12_RF_CHECKPOINT '}
 $args=@($runner,'inspect','--name',$name,'--profile',$p);if($Complete){$args+='--complete'}
 $r=Stage "$family-$p-inspect-$([guid]::NewGuid().ToString('N').Substring(0,8))" $py $args
 $line=Select-String -LiteralPath "$($r.dir)/stdout.log" -Pattern "^$prefix" | Select-Object -Last 1 -ExpandProperty Line
 if(!$line){throw "Checkpoint inspect produced no $prefix record"};return ($line.Substring($prefix.Length) | ConvertFrom-Json)
}
function SmokeDEIM([string]$p){
 $name="mmd-r12-deim-$p-$JobId-smoke";$base=@('r11_deim.py','fit','--name',$name,'--profile',$p,'--stop-file',$stopFile)
 $null=Stage "deim-$p-smoke1" $deim ($base+@('--interrupt-after-epoch','1')) 75
 $onePath="$job/deim-$p-epoch1.json"
 if($Resume -and (Test-Path $onePath)){$one=Get-Content $onePath -Raw | ConvertFrom-Json}else{$one=Checkpoint deim $name $p;$one | ConvertTo-Json -Depth 10 | Set-Content $onePath}
 $null=Stage "deim-$p-smoke2" $deim ($base+@('--resume','--interrupt-after-epoch','2')) 75;$two=Checkpoint deim $name $p
 if($one.completed_epochs -ne 1 -or $two.completed_epochs -ne 2 -or $two.elapsed_seconds -le $one.elapsed_seconds -or $two.ema_updates -le $one.ema_updates -or $two.optimizer_steps_max -le $one.optimizer_steps_max){throw 'DEIM resume smoke failed checkpoint/optimizer progress checks'}
 if([Math]::Max($one.peak_reserved_mib,$two.peak_reserved_mib) -gt $two.device_total_mib-512){$script:lastFailure=@{Classification='MEMORY_HEADROOM'};throw 'DEIM smoke lacks 512 MiB reserved-memory headroom'}
 $out="$job/deim-$p-preview";$null=Stage "deim-$p-preview" $deim @('r11_deim.py','collect','--name',$name,'--output',$out,'--profile',$p,'--smoke-preview','--stop-file',$stopFile)
 $report=Get-Content "$out/report.json" -Raw | ConvertFrom-Json
 if($report.images -ne 24 -or $report.checkpoint_sha256 -ne $two.checkpoint_sha256){throw 'DEIM preview does not match resumed smoke checkpoint'}
 SaveAdmission deim $p $name $two $report
}
function SmokeRF([string]$p){
 [void](RfCompliance);$name="mmd-r12-rf-$p-$JobId-smoke";$base=@('r12_rfdetr.py','fit','--name',$name,'--profile',$p,'--stop-file',$stopFile)
 $null=Stage "rf-$p-smoke1" $rf ($base+@('--interrupt-after-epoch','1')) 75
 $onePath="$job/rf-$p-epoch1.json"
 if($Resume -and (Test-Path $onePath)){$one=Get-Content $onePath -Raw | ConvertFrom-Json}else{$one=Checkpoint rf $name $p;$one | ConvertTo-Json -Depth 10 | Set-Content $onePath}
 $null=Stage "rf-$p-smoke2" $rf ($base+@('--resume','--interrupt-after-epoch','2')) 75;$two=Checkpoint rf $name $p
 if($one.completed_epochs -ne 1 -or $two.completed_epochs -ne 2 -or $two.elapsed_seconds -le $one.elapsed_seconds -or $two.ema_updates -le $one.ema_updates -or $two.optimizer_steps_max -le $one.optimizer_steps_max){throw 'RF-DETR resume smoke failed checkpoint/optimizer progress checks'}
 if([Math]::Max($one.peak_reserved_mib,$two.peak_reserved_mib) -gt $two.device_total_mib-512){$script:lastFailure=@{Classification='MEMORY_HEADROOM'};throw 'RF-DETR smoke lacks 512 MiB reserved-memory headroom'}
 $out="$job/rf-$p-preview";$null=Stage "rf-$p-preview" $rf @('r12_rfdetr.py','collect','--name',$name,'--output',$out,'--profile',$p,'--smoke-preview','--stop-file',$stopFile)
 $report=Get-Content "$out/report.json" -Raw | ConvertFrom-Json
 if($report.images -ne 24 -or $report.checkpoint_sha256 -ne $two.checkpoint_sha256){throw 'RF-DETR preview does not match resumed smoke checkpoint'}
 SaveAdmission rf $p $name $two $report
}
function SaveAdmission([string]$family,[string]$p,[string]$name,$checkpoint,$report){
 $marker=@{identity=(Identity $family $p);profile=$p;run=$name;checkpoint=$checkpoint;preview=$report;job_id=$JobId}
 New-Item -ItemType Directory -Path $root -Force | Out-Null
 $marker | ConvertTo-Json -Depth 12 | Set-Content "$root/$family-admission.json"
 $marker | ConvertTo-Json -Depth 12 | Set-Content "$job/$family-admission.json"
}
function EnsureAdmission([string]$family){
 $path="$job/$family-admission.json"
 if(Test-Path $path){$m=Get-Content $path -Raw | ConvertFrom-Json;if($m.identity -eq (Identity $family $m.profile)){return $m}}
 $prior="$root/$family-admission.json"
 if($family -eq 'deim' -and !(Test-Path $prior)){$prior='runs/val/mmd-r11-jobs/deim-admission.json'}
 if(Test-Path $prior){$m=Get-Content $prior -Raw | ConvertFrom-Json
  if($family -eq 'deim' -and $m.identity -eq (R11Identity ([string]$m.profile))){$m.identity=Identity deim ([string]$m.profile);$m.job_id='reused-r11';$m | ConvertTo-Json -Depth 12 | Set-Content $path;return $m}
  if($m.identity -eq (Identity $family ([string]$m.profile))){Copy-Item $prior $path;return $m}
 }
 throw "Queue preflight: no matching $family CUDA smoke admission; run $family smoke/admit first."
}
function AssertDisk([string]$family,$marker){
 $suffix=if($family -eq 'rf'){'last.ckpt'}else{'last.pth'}
 $bytes=(Get-Item "runs/rgbdt/$($marker.run)/$suffix").Length
 $free=([IO.DriveInfo]::new([IO.Path]::GetPathRoot($repo))).AvailableFreeSpace
 # Measured smoke checkpoint scales the reserve for last/temp/best payloads, plus logs/candidates.
 $required=4L*$bytes+1GB
 if($free -lt $required){throw "R5A_SHARED_INPUT: insufficient disk before $family; free=$free required=$required based on smoke checkpoint=$bytes"}
}
function FormalDEIM([string]$p){
 $m=EnsureAdmission deim;if($m.identity -ne (Identity deim $p)){throw 'DEIM formal profile differs from admitted smoke profile'}
 AssertDisk deim $m
 $name="mmd-r12-deim-$p-$JobId-train";$args=@('r11_deim.py','fit','--name',$name,'--profile',$p,'--stop-file',$stopFile);$complete="runs/rgbdt/$name/complete.json"
 if($Resume -and (Test-Path $complete)){$null=Checkpoint deim $name $p -Complete}
 else{if($Resume -and (Test-Path "runs/rgbdt/$name") -and !(Test-Path "runs/rgbdt/$name/last.pth")){throw 'DEIM existing run has no resumable checkpoint'};if($Resume -and (Test-Path "runs/rgbdt/$name/last.pth")){$null=Checkpoint deim $name $p;$args+='--resume'};$null=Stage 'deim-train' $deim $args}
 $null=Checkpoint deim $name $p -Complete;$out="$job/deim-candidates";$null=Stage 'deim-collect' $deim @('r11_deim.py','collect','--name',$name,'--output',$out,'--profile',$p,'--stop-file',$stopFile)
 $null=Stage 'deim-score' $fusion @('r11_candidate_eval.py','--candidate-dir',$out,'--output',"$job/deim-score",'--candidate-family','deim','--stop-file',$stopFile)
 $null=Stage 'deim-native-score' $fusion @('r11_candidate_eval.py','--candidate-dir',"$out/native",'--output',"$job/deim-native-score",'--candidate-family','deim','--stop-file',$stopFile)
}
function FormalRF([string]$p){
 [void](RfCompliance);$m=EnsureAdmission rf;if($m.identity -ne (Identity rf $p)){throw 'RF-DETR formal profile differs from admitted smoke profile'}
 AssertDisk rf $m
 $name="mmd-r12-rf-$p-$JobId-train";$args=@('r12_rfdetr.py','fit','--name',$name,'--profile',$p,'--stop-file',$stopFile);$complete="runs/rgbdt/$name/complete.json"
 if($Resume -and (Test-Path $complete)){$null=Checkpoint rf $name $p -Complete}
 else{if($Resume -and (Test-Path "runs/rgbdt/$name") -and !(Test-Path "runs/rgbdt/$name/last.ckpt")){throw 'RF existing run has no resumable checkpoint'};if($Resume -and (Test-Path "runs/rgbdt/$name/last.ckpt")){$null=Checkpoint rf $name $p;$args+='--resume'};$null=Stage 'rf-train' $rf $args}
 $null=Checkpoint rf $name $p -Complete;$out="$job/rf-candidates";$null=Stage 'rf-collect' $rf @('r12_rfdetr.py','collect','--name',$name,'--output',$out,'--profile',$p,'--stop-file',$stopFile)
 $null=Stage 'rf-score' $fusion @('r12_candidate_eval.py','--candidate-dir',$out,'--output',"$job/rf-score",'--candidate-family','rf','--stop-file',$stopFile)
}
try{
 Publish 'initializing';. "$PSScriptRoot/r5a_windows_process.ps1";. "$PSScriptRoot/r5a_windows_queue.ps1"
 $plan=Get-Content "$job/plan.json" -Raw | ConvertFrom-Json
 if($plan.code_identity -ne (CodeIdentity)){throw 'Source changed between scheduling and execution'}
 if($plan.job_id -ne $JobId -or $plan.kind -ne $Kind){throw 'Run parameters differ from saved plan'}
 $AfterR10JobId=[string]$plan.after_r10_job_id;$Profile=[string]$plan.profile;$RfProfile=[string]$plan.rf_profile;$AutoAdmit=[bool]$plan.auto_admit
 $stages=if($Resume -and (Test-Path "$job/stages.json")){Get-Content "$job/stages.json" -Raw | ConvertFrom-Json -AsHashtable}else{@{}}
 if($Kind -eq 'RFSetup'){$null=Stage 'rf-setup' $deim @('r12_rf_setup.py','setup')}
 elseif($Kind -eq 'RFWeights'){$null=Stage 'rf-weights' $rf @('r12_rf_setup.py','weights')}
 elseif($Kind -eq 'Prepare'){$null=Stage 'rf-prepare' $deim @('r12_rfdetr.py','prepare')}
 else{
  if($Kind -in @('RFOnly','Queue','Admit')){[void](RfCompliance)}
  if($Kind -eq 'Queue'){
   # Fail before requesting GPU ownership if either admission is missing or stale.
   if($AutoAdmit){
    $dp=if($Profile){$Profile}else{'L-1024-b2'};$rp=if($RfProfile){$RfProfile}else{'M-1024-b2-a8'}
   }else{
    $dm=EnsureAdmission deim;$rm=EnsureAdmission rf
    if($Profile -and $Profile -ne $dm.profile){throw 'DEIM requested profile differs from admission'}
    if($RfProfile -and $RfProfile -ne $rm.profile){throw 'RF requested profile differs from admission'}
    $dp=[string]$dm.profile;$rp=[string]$rm.profile
   }
   $null=Stage 'deim-cpu-preflight' $deim @('r12_preflight.py','--profile',$dp)
   $null=Stage 'rf-cpu-preflight' $rf @('r12_rfdetr.py','preflight','--profile',$rp)
  }
  if($Kind -eq 'DEIMOnly'){
   $dm=EnsureAdmission deim
   if($Profile -and $Profile -ne $dm.profile){throw 'DEIM requested profile differs from admission'}
   $null=Stage 'deim-cpu-preflight' $deim @('r12_preflight.py','--profile',([string]$dm.profile))
  }
  if($Kind -eq 'RFOnly'){
   # Independent RF path: no DEIM imports/preflight, TTA, or DEIM admission.
   $rp=if($RfProfile){$RfProfile}else{'M-1024-b2-a8'}
   $null=Stage 'rf-cpu-preflight' $rf @('r12_rfdetr.py','preflight','--profile',$rp)
  }
  $dependency="$sourceRoot/job-$AfterR10JobId"
  Publish 'waiting-for-RTfull'
  while(!(Test-Path "$dependency/exit_code.txt")){CheckStop;Start-Sleep -Seconds 30}
  $depStatus=Get-Content "$dependency/status.json" -Raw | ConvertFrom-Json
  # R10 publishes the exit file immediately before final status and mutex release.
  for($poll=0;$poll -lt 30 -and (Get-Content "$dependency/exit_code.txt" -Raw).Trim() -eq '0' -and $depStatus.state -ne 'completed';$poll++){
   CheckStop;Start-Sleep -Seconds 1;$depStatus=Get-Content "$dependency/status.json" -Raw | ConvertFrom-Json
  }
  if((Get-Content "$dependency/exit_code.txt" -Raw).Trim() -ne '0' -or $depStatus.state -ne 'completed' -or $depStatus.kind -ne 'Train'){throw 'RTfull dependency did not complete successfully; R12 leaves its job untouched'}
  $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
  while(!$owned){CheckStop;try{$owned=$mutex.WaitOne(1000)}catch [Threading.AbandonedMutexException]{$owned=$true}}
  $pids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object {$_ -match '^\s*\d+\s*$'} | ForEach-Object{[int]$_});$busy=@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object{$_.Id -in $pids});if($busy.Count){throw 'An existing CUDA Python process is active; R12 will not stop it'}
  $baseline=Get-R5AResourceHealth -WorkingDirectory $repo;if(!$baseline.Ok){throw "Unhealthy GPU/commit baseline: $($baseline.Reason)"}
  Add-Type -Name Power -Namespace MmdR12 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
  if([MmdR12.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Failed to prevent idle sleep'};$awake=$true
  if($Kind -eq 'Queue'){
   $lastFailure=$null
   try{
    $null=Stage 'rt-views-collect' $fusion @('r11_rt_views.py','collect','--output',"$job/rt-views",'--stop-file',$stopFile)
    $null=Stage 'rt-views-score' $fusion @('r11_rt_views.py','score','--output',"$job/rt-views",'--stop-file',$stopFile)
   }catch{
    if(!$lastFailure -or $lastFailure.Classification -notin @('CUDA_OOM','NATIVE_CRASH','COMMIT_EXHAUSTED')){throw}
    $failures.Add(@{family='RTViews';classification=$lastFailure.Classification;error=$_.Exception.Message})
    $health=Wait-R5AResourceRecovery -Baseline $baseline -CudaProbe -PythonPath $fusion -WorkingDirectory $repo -LogDirectory "$job/rt-views-recovery" -ShouldStop {Test-Path $stopFile}
    if(!$health.Ok){throw 'GPU did not recover after RTViews failure'}
   }
  }
  if($Kind -in @('DEIMSmoke','Admit') -or ($Kind -eq 'Queue' -and $AutoAdmit)){
   $profiles=if($Profile){@($Profile)}else{@((Get-Content 'mmd_r11_deim.json' -Raw | ConvertFrom-Json).smoke_profiles.id)};$admitted=$false
   if($Kind -eq 'Queue'){try{$existing=EnsureAdmission deim;if($Profile -and $Profile -ne $existing.profile){throw 'DEIM requested profile differs from existing admission'};$admitted=$true}catch{if($_.Exception.Message -notlike 'Queue preflight: no matching*'){throw}}}
   foreach($p in $profiles){if($admitted){break};$lastFailure=$null;try{$null=Stage "deim-$p-preflight" $deim @('r11_deim.py','preflight','--profile',$p);SmokeDEIM $p;$admitted=$true;break}catch{if(!$lastFailure -or $lastFailure.Classification -notin @('CUDA_OOM','MEMORY_HEADROOM')){throw};$health=Wait-R5AResourceRecovery -Baseline $baseline -CudaProbe -PythonPath $fusion -WorkingDirectory $repo -LogDirectory "$job/deim-$p-recovery" -ShouldStop {Test-Path $stopFile};if(!$health.Ok){throw 'GPU did not recover after DEIM smoke'};Publish 'next-deim-smoke-profile' $p}}
   if(!$admitted){if($Kind -ne 'Queue'){throw 'No DEIM smoke profile passed the finite CUDA smoke/headroom gate'};$deimBlocked=$true;$failures.Add(@{family='DEIM';classification='NO_SMOKE_ADMISSION';error='All registered profiles failed memory admission'})}
  }
  if($Kind -in @('RFOnly','RFSmoke','Admit') -or ($Kind -eq 'Queue' -and $AutoAdmit)){
   $profiles=if($RfProfile){@($RfProfile)}else{@((Get-Content 'mmd_r12_rfdetr.json' -Raw | ConvertFrom-Json).smoke_profiles.id)};$admitted=$false
   if($Kind -in @('Queue','RFOnly','DEIMOnly')){try{$existing=EnsureAdmission rf;if($RfProfile -and $RfProfile -ne $existing.profile){throw 'RF requested profile differs from existing admission'};$admitted=$true}catch{if($_.Exception.Message -notlike 'Queue preflight: no matching*'){throw}}}
   foreach($p in $profiles){if($admitted){break};$lastFailure=$null;try{SmokeRF $p;$admitted=$true;break}catch{if(!$lastFailure -or $lastFailure.Classification -notin @('CUDA_OOM','MEMORY_HEADROOM')){throw};$health=Wait-R5AResourceRecovery -Baseline $baseline -CudaProbe -PythonPath $fusion -WorkingDirectory $repo -LogDirectory "$job/rf-$p-recovery" -ShouldStop {Test-Path $stopFile};if(!$health.Ok){throw 'GPU did not recover after RF smoke'};Publish 'next-rf-smoke-profile' $p}}
   if(!$admitted){throw 'No RF-DETR smoke profile passed the finite CUDA smoke/headroom gate; preserve evidence and repair before manually choosing DEIMOnly'}
  }
  if($Kind -eq 'DEIMOnly'){
   $deimAdmission=EnsureAdmission deim
   FormalDEIM ([string]$deimAdmission.profile)
  }
  if($Kind -eq 'RFOnly'){
   $rfAdmission=EnsureAdmission rf
   FormalRF ([string]$rfAdmission.profile)
  }
  if($Kind -eq 'Queue'){
   if(!$deimBlocked){$deimAdmission=EnsureAdmission deim;$p=[string]$deimAdmission.profile}
   if(!$rfBlocked){$rfAdmission=EnsureAdmission rf;$rfp=[string]$rfAdmission.profile}
   # Only frozen RT1400 views are used; no RTfull candidate is substituted.

   foreach($family in @('DEIM','RF')){if(($family -eq 'DEIM' -and $deimBlocked) -or ($family -eq 'RF' -and $rfBlocked)){continue};CheckStop;$lastFailure=$null;try{if($family -eq 'DEIM'){FormalDEIM $p}else{FormalRF $rfp};$completedFamilies.Add($family)}catch{
    $classification=if($lastFailure){$lastFailure.Classification}else{'PYTHON_ERROR'}
    $isolated=$classification -in @('CUDA_OOM','NATIVE_CRASH','COMMIT_EXHAUSTED')
    if(!$isolated){throw};$failures.Add(@{family=$family;classification=$classification;error=$_.Exception.Message})
    $script:code=0
    $health=Wait-R5AResourceRecovery -Baseline $baseline -CudaProbe -PythonPath $fusion -WorkingDirectory $repo -LogDirectory "$job/$family-recovery" -ShouldStop {Test-Path $stopFile}
    if(!$health.Ok){throw "Cannot safely continue after $family failure: $($health.Reason)"}
   }}
   if($completedFamilies.Contains('DEIM') -and $completedFamilies.Contains('RF')){$null=Stage 'joint-score' $fusion @('r12_candidate_eval.py','--joint','--deim-dir',"$job/deim-candidates",'--rf-dir',"$job/rf-candidates",'--output',"$job/joint-score",'--stop-file',$stopFile)}
   $failures | ConvertTo-Json -Depth 8 | Set-Content "$job/failures.json"
   if($failures.Count){$queueFailures=$true;$detail='One or more isolated family jobs failed; see failures.json'}
  }
 }
 $code=if($queueFailures){1}else{0}
}catch{$detail=$_.Exception.Message;if(Test-Path $stopFile){$code=75}elseif($code -in @(0,1)){$code=80};($_ | Format-List * -Force | Out-String)+"`n"+$_.ScriptStackTrace | Set-Content "$job/failure-$stamp.txt"}
finally{
 $failures | ConvertTo-Json -Depth 8 | Set-Content "$job/failures.json"
 if($awake){[void][MmdR12.Power]::SetThreadExecutionState(2147483648)};if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}
 Set-Content "$job/exit_code.txt" $code -Encoding ascii;Publish $(if($code -eq 0){'completed'}elseif($code -eq 75){'stopped'}else{'failed'})
}
exit $code
