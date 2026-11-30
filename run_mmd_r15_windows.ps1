#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Start','Run','Status','Stop')][string]$Mode,
 [ValidateSet('Smoke','Queue')][string]$Kind='Smoke',
 [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
 [string]$Plan='mmd_r15_queue.json',
 [string]$AdmissionJob,
 [switch]$Resume
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$repo=$PSScriptRoot;$root='runs/val/mmd-r15-jobs';$pointer="$root/current-job.txt"
if(!$JobId -and $Mode -in @('Status','Stop')){$JobId=(Get-Content $pointer -Raw).Trim()}
if(!$JobId){$JobId=Get-Date -Format 'yyyyMMdd-HHmmss'}
$job="$root/job-$JobId";$stopFile="$job/stop.requested"
# launch.json keeps the original hashes. Only a file named in the authorized revision record, whose recorded
# old hash equals the launch hash and whose recorded new hash equals the current file, is accepted.
function RecordedHash([string]$file){
 $now=(Get-FileHash $file -Algorithm SHA256).Hash
 if(!(Test-Path 'mmd_r15_deimv2_revision.json')){return $now}
 $rev=Get-Content 'mmd_r15_deimv2_revision.json' -Raw | ConvertFrom-Json
 if($rev.schema -ne 'mmd-r15-deimv2-revision-v1' -or $rev.job_id -ne '20261129-003315'){return $now}
 $f=$rev.files.PSObject.Properties[$file]
 if($null -ne $f -and $f.Value.new_sha256 -eq $now){return $f.Value.old_sha256}
 return $now
}
function SourceMatches($entry){(RecordedHash $entry.Name) -eq $entry.Value}
if($Mode -eq 'Status'){
 Get-Content "$job/status.json" -ErrorAction SilentlyContinue
 if(Test-Path "$job/exit_code.txt"){ "Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())" }
 "Logs: $job";exit 0
}
if($Mode -eq 'Stop'){
 if(!(Test-Path $job)){throw 'Unknown R15 job'}
 Set-Content $stopFile stop -Encoding ascii;"Cooperative stop requested: $stopFile";exit 0
}
if($Mode -eq 'Start'){
 $task="MMD-R15-$Kind"
 if((Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue).State -eq 'Running'){throw 'R15 task is already running'}
 if($Resume){
  $saved=Get-Content "$job/launch.json" -Raw | ConvertFrom-Json
  $Kind=$saved.kind;$AdmissionJob=$saved.admission_job
  foreach($entry in $saved.source.PSObject.Properties){if(!(SourceMatches $entry)){throw "Resume source differs: $($entry.Name)"}}
  if(Test-Path $stopFile){Remove-Item $stopFile}
  if(Test-Path "$job/exit_code.txt"){Move-Item "$job/exit_code.txt" "$job/exit_code.before-resume-$(Get-Date -Format yyyyMMddHHmmss).txt"}
 }else{
  if(Test-Path $job){throw 'Use fresh JobId or Resume'}
  New-Item -ItemType Directory "$job/source" -Force | Out-Null
  Copy-Item $Plan "$job/plan.json"
  $q=Get-Content $Plan -Raw | ConvertFrom-Json
  $source=@{}
  $helpers=@('r15_acceptance.py','r11_deim.py','r11_deim_setup.py','r11_deim_runtime.py','r12_deim_transforms.py','r7_rtdetr.py','r12_rfdetr.py','r12_rf_runtime.py','r12_rf_parity_evidence.py','r12_rf_export_recovery.py','r4b_collect_candidates.py','train_bt.py','r11_candidate_eval.py','e05_competition_eval.py','postproc_eval.py','r14_astra_research.py','r9_cpu/d2_rt_duplicates_lib.py','mmd_r12_rf_source.json','mmd_r12_rfdetr.json','mmd_r14_v09.json','docs/MMD_R14_assets.json')
  foreach($file in (@('run_mmd_r15_windows.ps1','r15_artifacts.py','r15_score.py','r5a_windows_process.ps1')+$helpers+@($q.tasks.runtime)+@($q.tasks.config) | Select-Object -Unique)){
   if(!(Test-Path $file)){throw "Source missing: $file"}
   $source[$file]=(Get-FileHash $file -Algorithm SHA256).Hash
   $target=Join-Path "$job/source" $file;New-Item -ItemType Directory (Split-Path $target -Parent) -Force | Out-Null;Copy-Item $file $target
  }
  @{job_id=$JobId;kind=$Kind;admission_job=$AdmissionJob;source=$source} | ConvertTo-Json -Depth 8 | Set-Content "$job/launch.json"
 }
 $engine=(Get-Process -Id $PID).Path
 $arguments='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -Kind {1} -JobId {2}' -f $PSCommandPath,$Kind,$JobId
 if($Resume){$arguments+=' -Resume'}
 $action=New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $repo
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
 Set-Content $pointer $JobId;Start-ScheduledTask -TaskName $task
 "R15 $Kind launched: $JobId; logs: $job; final exit: $job/exit_code.txt";exit 0
}
. "$repo/r5a_windows_process.ps1"
$fusion='C:\Users\96451\.conda\envs\fusion\python.exe'
$stamp=Get-Date -Format yyyyMMdd-HHmmss;$code=1;$owned=$false;$awake=$false;$detail='';$mutex=$null
$stages=if($Resume -and (Test-Path "$job/stages.json")){Get-Content "$job/stages.json" -Raw | ConvertFrom-Json -AsHashtable}else{@{}}
$failed=[Collections.Generic.List[object]]::new()
function Publish([string]$state,[string]$stage=''){
 @{state=$state;stage=$stage;kind=$Kind;job_id=$JobId;detail=$detail;utc=[DateTime]::UtcNow.ToString('o');logs=$job} | ConvertTo-Json | Set-Content "$job/status.json"
}
function CheckStop {if(Test-Path $stopFile){$script:code=75;throw 'Cooperative stop'}}
function Stage([string]$label,[string]$py,[string[]]$arguments,[int]$expected=0){
 CheckStop
 foreach($entry in $launch.source.PSObject.Properties){if(!(SourceMatches $entry)){throw "Source changed before $label : $($entry.Name)"}}
 if($Resume -and $stages.ContainsKey($label) -and $stages[$label].success){return}
 if($Resume -and ($arguments[1] -eq 'collect' -or $arguments[0] -eq 'r15_score.py')){
  $index=[Array]::IndexOf($arguments,'--output')
  if($index -ge 0 -and (Test-Path $arguments[$index+1])){Move-Item $arguments[$index+1] ($arguments[$index+1]+".interrupted-$stamp")}
 }
 $dir="$job/logs/$label-$stamp";New-Item -ItemType Directory $dir -Force | Out-Null;Publish 'running' $label
 $pythonPath=if([IO.Path]::IsPathRooted($py)){$py}else{Join-Path $repo $py}
 $r=Invoke-R5AChildProcess -PythonPath $pythonPath -PythonArgs $arguments -WorkingDirectory $repo -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 15 -OnPoll {
  $h=Get-R5AResourceHealth -WorkingDirectory $repo
  @{utc=$h.sampled_utc;commit_percent=$h.commit_percent;gpu=$h.gpu_query} | ConvertTo-Json -Compress | Add-Content "$dir/telemetry.jsonl"
 }
 Set-Content "$dir/exit_code.txt" $r.Code -Encoding ascii;$r | ConvertTo-Json -Depth 6 | Set-Content "$dir/process.json"
 $record=@{code=$r.Code;success=($r.Code -eq $expected -and $r.CleanupOk);logs=$dir;cleanup=$r.CleanupOk};$stages[$label]=$record
 $stages | ConvertTo-Json -Depth 8 | Set-Content "$job/stages.json"
 if(!$record.success){if($r.Code -eq 75){$script:code=75};throw "Stage $label exit=$($r.Code) cleanup=$($r.CleanupOk)"}
}
try{
 Publish 'initializing'
 $launch=Get-Content "$job/launch.json" -Raw | ConvertFrom-Json
 foreach($entry in $launch.source.PSObject.Properties){if(!(SourceMatches $entry)){throw "Source changed: $($entry.Name)"}}
 $AdmissionJob=$launch.admission_job;$q=Get-Content "$job/plan.json" -Raw | ConvertFrom-Json
 $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
 while(!$owned){CheckStop;try{$owned=$mutex.WaitOne(1000)}catch [Threading.AbandonedMutexException]{$owned=$true}}
 $pids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object {$_ -match '^\s*\d+\s*$'} | ForEach-Object{[int]$_})
 if(@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object {$_.Id -in $pids}).Count){throw 'Existing CUDA Python process active'}
 $health=Get-R5AResourceHealth -WorkingDirectory $repo;if(!$health.Ok){throw "Unhealthy baseline: $($health.Reason)"}
 Add-Type -Name Power -Namespace MmdR15 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
 if([MmdR15.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Failed preventing sleep'};$awake=$true
 foreach($t in $q.tasks){
  CheckStop;$id=$t.id;$stage="$job/$id"
  # A task already sealed as completed is never re-entered on resume (its delivered evidence stays byte-identical).
  if($Resume -and (Test-Path "$stage/artifact_index.json") -and (Test-Path "$stage/exit_code.txt") -and (Get-Content "$stage/exit_code.txt" -Raw).Trim() -eq '0' -and (Get-Content "$stage/status.json" -Raw | ConvertFrom-Json).state -eq 'completed'){continue}
  New-Item -ItemType Directory $stage -Force | Out-Null
  $name="mmd-r15-$id-$JobId-$($Kind.ToLower())";$base=@($t.runtime,'--config',$t.config,'--name',$name)
  try{
   Stage "$id-prepare" $t.python (@($t.runtime,'prepare','--config',$t.config,'--name',"$name-preflight"))
   if($Kind -eq 'Smoke'){
    if($t.slot -eq 'deim'){
     Stage "$id-memory-probe" $t.python @($t.runtime,'memory_probe','--config',$t.config,'--name',"$name-memory",'--output',"$stage/memory-probe",'--stop-file',$stopFile)
    }
    $smokeArgs=@($t.runtime,'fit','--config',$t.config,'--name',$name,'--stop-file',$stopFile,'--interrupt-after-epoch','1')
    if($Resume -and ((Test-Path "runs/rgbdt/$name/last.ckpt") -or (Test-Path "runs/rgbdt/$name/last.pth"))){$smokeArgs+='--resume'}
    Stage "$id-smoke1" $t.python $smokeArgs 75
    if(!(Test-Path "$stage/epoch1.json")){Copy-Item "runs/rgbdt/$name/inspection.json" "$stage/epoch1.json"}
    Stage "$id-smoke2" $t.python (@($t.runtime,'fit','--config',$t.config,'--name',$name,'--stop-file',$stopFile,'--resume','--interrupt-after-epoch','2')) 75
    Stage "$id-preview" $t.python (@($t.runtime,'collect','--config',$t.config,'--name',$name,'--preview','--output',"$stage/preview",'--stop-file',$stopFile))
    Stage "$id-native" $t.python (@($t.runtime,'native_score','--config',$t.config,'--output',"$stage/preview"))
    Stage "$id-score" $fusion @('r15_score.py','--candidate-dir',"$stage/preview",'--output',"$stage/preview-score",'--slot',$t.slot,'--preview')
    Stage "$id-admit" $fusion @('r15_artifacts.py','admit','--config',$t.config,'--runtime',$t.runtime,'--name',$name,'--output',$stage)
   }else{
    $admissionId=if($t.admission_job){[string]$t.admission_job}else{$AdmissionJob}
    $admission="$root/job-$admissionId/$id/admission.json"
    $ad=Get-Content $admission -Raw | ConvertFrom-Json
    if(!$ad.admitted -or $ad.config_sha256 -ne (Get-FileHash $t.config -Algorithm SHA256).Hash.ToLower() -or $ad.runtime_sha256 -ne (RecordedHash $t.runtime).ToLower()){throw 'No matching CUDA smoke admission'}
    Copy-Item $admission "$stage/admission.json"
    $args=@($t.runtime,'fit','--config',$t.config,'--name',$name,'--stop-file',$stopFile)
    if($Resume -and (Test-Path "runs/rgbdt/$name/metrics.csv") -and !($stages.ContainsKey("$id-train") -and $stages["$id-train"].success)){
     Copy-Item "runs/rgbdt/$name/metrics.csv" "runs/rgbdt/$name/metrics.before-resume-$stamp.csv"
    }
    if($Resume -and (Test-Path "runs/rgbdt/$name/last.ckpt")){$args+='--resume'}
    if($Resume -and (Test-Path "runs/rgbdt/$name/last.pth")){$args+='--resume'}
    Stage "$id-train" $t.python $args
    foreach($w in @('final','best')){
     Stage "$id-$w-collect" $t.python @($t.runtime,'collect','--config',$t.config,'--name',$name,'--weights',$w,'--output',"$stage/$w",'--stop-file',$stopFile)
     Stage "$id-$w-native" $t.python @($t.runtime,'native_score','--config',$t.config,'--output',"$stage/$w")
     Stage "$id-$w-score" $fusion @('r15_score.py','--candidate-dir',"$stage/$w",'--output',"$stage/$w-score",'--slot',$t.slot)
     Stage "$id-$w-accept" $fusion @('r15_acceptance.py','--folder',"$stage/$w")
    }
    Stage "$id-deliver" $fusion @('r15_artifacts.py','deliver','--config',$t.config,'--name',$name,'--output',$stage)
   }
   Set-Content "$stage/exit_code.txt" 0 -Encoding ascii
   @{state='completed';run=$name;path=$stage} | ConvertTo-Json | Set-Content "$stage/status.json"
   if($Kind -eq 'Queue'){
    $index=Get-Content "$stage/artifact_index.json" -Raw | ConvertFrom-Json -AsHashtable
    # Final delivery subprocess has now exited; include its complete logs/process exit too.
    foreach($log in Get-ChildItem "$job/logs" -Directory | Where-Object {$_.Name.StartsWith("$id-")}){
     Copy-Item $log.FullName "$stage/evidence/logs" -Recurse -Force
    }
    Copy-Item "$job/stages.json" "$stage/evidence/stages.json" -Force
    foreach($file in Get-ChildItem $stage -Recurse -File | Where-Object {$_.Name -ne 'artifact_index.json'}){
     $relative=[IO.Path]::GetRelativePath((Resolve-Path $stage),$file.FullName).Replace('\','/')
     $index.files[$relative]=@{sha256=(Get-FileHash $file.FullName -Algorithm SHA256).Hash.ToLower();bytes=$file.Length}
    }
    $index | ConvertTo-Json -Depth 40 | Set-Content "$stage/artifact_index.json" -Encoding utf8
   }
  }catch{
   ($_ | Out-String)+$_.ScriptStackTrace | Set-Content "$stage/failure-$stamp.txt"
   $failed.Add(@{id=$id;error=$_.Exception.Message});Set-Content "$stage/exit_code.txt" $(if($code -eq 75){75}else{1})
   @{state='failed';run=$name;path=$stage;error=$_.Exception.Message} | ConvertTo-Json | Set-Content "$stage/status.json"
   if($code -eq 75 -or (Test-Path $stopFile)){throw}
   if(@($stages.Values | Where-Object {!$_.cleanup}).Count){throw 'Process cleanup failed; stop queue'}
   $health=Get-R5AResourceHealth -WorkingDirectory $repo;if(!$health.Ok){throw 'Resources not healthy after isolated failure'}
  }
 }
 $code=if($failed.Count){1}else{0}
}catch{
 $detail=$_.Exception.Message;($_ | Out-String)+$_.ScriptStackTrace | Set-Content "$job/failure-$stamp.txt"
}finally{
 $failed | ConvertTo-Json -Depth 8 | Set-Content "$job/failures.json"
 if($awake){[void][MmdR15.Power]::SetThreadExecutionState(2147483648)}
 if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}
 Set-Content "$job/exit_code.txt" $code -Encoding ascii;Publish $(if($code -eq 0){'completed'}elseif($code -eq 75){'stopped'}else{'failed'})
}
exit $code
