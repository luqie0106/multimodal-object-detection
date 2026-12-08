#Requires -Version 7.0
param(
 [Parameter(Mandatory)][ValidateSet('Check','Start','Run','Status')][string]$Mode,
 [ValidateSet('Smoke','Train')][string]$Kind='Smoke',
 [ValidateSet(1024,1280)][int]$Resolution=1024,
 [string]$Config='mmd_r17_astra_deim_tail.json',
 [string]$Approval,
 [string]$SmokeAdmission,
 [ValidatePattern('^[A-Za-z0-9_.-]+$')][string]$JobId,
 [switch]$Resume,
 [Nullable[datetime]]$At
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$repo=$PSScriptRoot
if(!$JobId){$JobId=Get-Date -Format yyyyMMdd-HHmmss}
$job="runs/val/mmd-r17-astra-jobs/$JobId"
$run="runs/rgbdt/mmd-r17-astra-tail$Resolution-$JobId-$($Kind.ToLower())"
$py="$repo/.r11-envs/deim/Scripts/python.exe"
$fusion='C:/Users/96451/.conda/envs/fusion/python.exe'
if($Mode -eq 'Status'){
 Get-Content "$job/status.json" -ErrorAction SilentlyContinue
 if(Test-Path "$job/exit_code.txt"){ "Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())" }
 "Logs: $job/logs";exit 0
}
if(!$Approval){throw 'An explicit user-approved recipe/runtime hash document is required'}
if($Kind -eq 'Train' -and !$SmokeAdmission){throw 'Exact CUDA smoke admission path is required'}
. "$repo/r5a_windows_process.ps1"
$operation=if($Kind -eq 'Smoke'){'cuda_smoke'}else{'train'}
function CheckApproval {
 $a=Get-Content $Approval -Raw | ConvertFrom-Json
 if(!$a.approved -or !$a.approved_by_user -or $operation -notin $a.operations){throw 'No user approval for this operation'}
 if($a.runtime_sha256 -ne (Get-FileHash r17_astra_deim.py -Algorithm SHA256).Hash.ToLower()){throw 'Approved runtime differs'}
}
function Stage([string]$label,[string]$python,[string[]]$arguments,[int]$expected=0){
 foreach($entry in $script:launch.source.PSObject.Properties){if((Get-FileHash $entry.Name -Algorithm SHA256).Hash.ToLower() -ne $entry.Value){throw "Source changed: $($entry.Name)"}}
 if($Resume -and $script:stages.ContainsKey($label) -and $script:stages[$label].success){return}
 $dir="$job/logs/$label-$(Get-Date -Format yyyyMMdd-HHmmss)"
 New-Item -ItemType Directory $dir -Force | Out-Null
 @{state='running';stage=$label;kind=$Kind;run=$run} | ConvertTo-Json | Set-Content "$job/status.json"
 $r=Invoke-R5AChildProcess -PythonPath $python -PythonArgs $arguments -WorkingDirectory $repo `
     -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -PollSeconds 15
 $r | ConvertTo-Json -Depth 8 | Set-Content "$dir/process.json"
 Set-Content "$dir/exit_code.txt" $r.Code
 $script:stages[$label]=@{success=($r.Code -eq $expected -and $r.CleanupOk);code=$r.Code;cleanup=$r.CleanupOk;logs=$dir}
 $script:stages | ConvertTo-Json -Depth 8 | Set-Content "$job/stages.json"
 if(!$script:stages[$label].success){throw "Stage $label exit=$($r.Code), cleanup=$($r.CleanupOk)"}
}
CheckApproval
if($Mode -eq 'Check'){
 if(Test-Path $job){throw 'Use a fresh Check job directory'}
 New-Item -ItemType Directory "$job/logs" -Force | Out-Null
 $r=Invoke-R5AChildProcess -PythonPath $fusion -PythonArgs @('r17_astra_deim.py','check','--config',$Config,'--resolution',"$Resolution",'--approval',$Approval,'--operation',$operation,'--output',"$job/check.json") `
   -WorkingDirectory $repo -StdoutPath "$job/logs/stdout.log" -StderrPath "$job/logs/stderr.log"
 Set-Content "$job/exit_code.txt" $r.Code
 "R17 check complete; logs: $job/logs; final exit code: $($r.Code)";exit $r.Code
}
if($Mode -eq 'Start'){
 if($Resume){
  $saved=Get-Content "$job/launch.json" -Raw | ConvertFrom-Json
  if($saved.kind -ne $Kind -or $saved.resolution -ne $Resolution){throw 'Resume kind/resolution differ'}
  foreach($entry in $saved.source.PSObject.Properties){if((Get-FileHash $entry.Name -Algorithm SHA256).Hash.ToLower() -ne $entry.Value){throw "Resume source changed: $($entry.Name)"}}
 }else{
  if(Test-Path $job){throw 'Use fresh JobId or Resume'}
  New-Item -ItemType Directory "$job/source" -Force | Out-Null
  $files=@('run_mmd_r17_astra_windows.ps1','r17_astra_deim.py','r17_astra_cpu.py','r17_astra_score.py','r15_deimv2.py','r11_deim.py','r11_deim_runtime.py','r12_deim_transforms.py','r5a_windows_process.ps1','r15_score.py','mmd_r15_deimv2.json',$Config,$Approval)
  if($SmokeAdmission){$files+=$SmokeAdmission}
  $source=@{}
  foreach($file in $files | Select-Object -Unique){
   $source[$file]=(Get-FileHash $file -Algorithm SHA256).Hash.ToLower()
   $target=Join-Path "$job/source" ([IO.Path]::GetFileName($file));Copy-Item $file $target
  }
  @{kind=$Kind;resolution=$Resolution;config=$Config;approval=$Approval;smoke=$SmokeAdmission;source=$source;run=$run} | ConvertTo-Json -Depth 8 | Set-Content "$job/launch.json"
 }
 $task="MMD-R17-Astra-$JobId"
 if((Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue).State -eq 'Running'){throw 'This task is already running'}
 $args='-NoProfile -NonInteractive -WindowStyle Hidden -File "{0}" -Mode Run -Kind {1} -Resolution {2} -JobId {3} -Config "{4}" -Approval "{5}"' -f $PSCommandPath,$Kind,$Resolution,$JobId,$Config,$Approval
 if($SmokeAdmission){$args+=' -SmokeAdmission "'+$SmokeAdmission+'"'}
 if($Resume){$args+=' -Resume'}
 $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument $args -WorkingDirectory $repo
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 if($At){
  $trigger=New-ScheduledTaskTrigger -Once -At $At
  Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Trigger $trigger -Force | Out-Null
 }else{
  Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
  Start-ScheduledTask -TaskName $task
 }
 "R17 $Kind registered$(if(!$At){' and launched'}): $JobId; logs: $job/logs; final exit: $job/exit_code.txt";exit 0
}
$code=1;$owned=$false;$mutex=$null;$awake=$false
$launch=Get-Content "$job/launch.json" -Raw | ConvertFrom-Json
$stages=if($Resume -and (Test-Path "$job/stages.json")){Get-Content "$job/stages.json" -Raw | ConvertFrom-Json -AsHashtable}else{@{}}
try {
 # One-shot fail-closed check. No waiting/polling of the in-flight R15 queue.
 Stage 'upstream' $fusion @('r17_astra_deim.py','check','--config',$Config,'--resolution',"$Resolution",'--approval',$Approval,'--operation',$operation,'--output',"$job/upstream.json")
 $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
 try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
 if(!$owned){throw 'GPU lock remains occupied; no downstream job started'}
 $pids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object {$_ -match '^\s*\d+\s*$'})
 if($pids.Count){throw 'Existing GPU compute process; no downstream job started'}
 $health=Get-R5AResourceHealth -WorkingDirectory $repo
 if(!$health.Ok){throw "Unhealthy resource baseline: $($health.Reason)"}
 Add-Type -Name Power -Namespace MmdR17Astra -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
 if([MmdR17Astra.Power]::SetThreadExecutionState(2147483649) -eq 0){throw 'Failed preventing sleep'};$awake=$true
 $base=@('--config',$Config,'--resolution',"$Resolution",'--approval',$Approval)
 if($Kind -eq 'Smoke'){
  $first=@('r17_astra_deim.py','fit')+$base+@('--output',$run,'--interrupt-after-epoch','1')
  if($Resume -and (Test-Path "$run/last.pth")){$first+='--resume'}
  Stage 'epoch1' $py $first 75
  Stage 'epoch2-resume' $py (@('r17_astra_deim.py','fit')+$base+@('--output',$run,'--resume','--interrupt-after-epoch','2')) 75
  Stage 'export' $py (@('r17_astra_deim.py','collect')+$base+@('--run',$run,'--output',"$job/final",'--preview'))
 }else{
  $fit=@('r17_astra_deim.py','fit')+$base+@('--output',$run,'--smoke',$SmokeAdmission)
  if($Resume -and (Test-Path "$run/last.pth")){$fit+='--resume'}
  Stage 'train' $py $fit
  Stage 'export' $py (@('r17_astra_deim.py','collect')+$base+@('--run',$run,'--output',"$job/final"))
 }
 Stage 'native' $py @('r17_astra_deim.py','native_score','--config',$Config,'--resolution',"$Resolution",'--output',"$job/final")
 $score=@('r17_astra_score.py','--candidate-dir',"$job/final",'--output',"$job/final-score",'--slot','deim')
 if($Kind -eq 'Smoke'){$score+='--preview'}
 Stage 'score' $fusion $score
 if($Kind -eq 'Smoke'){
  Stage 'admit' $fusion @('r17_astra_deim.py','admit','--config',$Config,'--resolution',"$Resolution",'--run',$run,'--output',"$job/final")
 }
 $artifacts=@{}
 foreach($file in Get-ChildItem $job -File -Recurse){$artifacts[[IO.Path]::GetRelativePath((Resolve-Path $job),$file.FullName)]=@{bytes=$file.Length;sha256=(Get-FileHash $file.FullName -Algorithm SHA256).Hash.ToLower()}}
 $artifacts | ConvertTo-Json -Depth 8 | Set-Content "$job/artifact_index.json"
 $code=0
}catch{
 ($_ | Out-String)+$_.ScriptStackTrace | Set-Content "$job/failure.txt"
}finally{
 if($awake){[void][MmdR17Astra.Power]::SetThreadExecutionState(2147483648)}
 if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}
 Set-Content "$job/exit_code.txt" $code -Encoding ascii
 @{state=$(if($code -eq 0){'completed'}else{'failed'});run=$run;kind=$Kind} | ConvertTo-Json | Set-Content "$job/status.json"
}
exit $code
