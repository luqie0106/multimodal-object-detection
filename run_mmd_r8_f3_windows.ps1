#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Start','Run','Status','Stop')][string]$Mode,
    [ValidatePattern('^\d{8}-\d{6}$')][string]$E1JobId,
    [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId,
    [string]$TestZip,
    [string]$R1Checkpoint='runs/rgbdt/mmd-r7-r1-full-20261125-223518-r1-train/weights/last.pt',
    [string]$R1CacheRoot='runs/val/mmd-r7-f2/r1-20261125-223518-r1/test/candidates'
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
. "$PSScriptRoot/r5a_windows_process.ps1"
$root='runs/val/mmd-r8-f3'
$pointer="$root/current-job.txt"
$task='MMD-R8-F3'
$python='C:\Users\96451\.conda\envs\fusion\python.exe'
if(!$JobId -and $Mode -eq 'Start') { $JobId=Get-Date -Format 'yyyyMMdd-HHmmss' }
if(!$JobId -and (Test-Path $pointer)) { $JobId=(Get-Content $pointer -Raw).Trim() }
if(!$JobId) { throw 'Provide -JobId or start an F3 job first.' }
$job="$root/job-$JobId"
if($Mode -eq 'Status') {
    Get-Content "$job/status.json"
    if(Test-Path "$job/exit_code.txt") { "Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())" }
    "Logs: $job"
    exit 0
}
if($Mode -eq 'Stop') {
    if(!(Test-Path $job)) { throw 'Unknown F3 job.' }
    Set-Content "$job/stop.requested" -Value 'stop' -Encoding ascii
    "Cooperative stop requested: $job/stop.requested"
    exit 0
}
if(!$E1JobId -or !$TestZip) { throw 'Start/Run requires -E1JobId and -TestZip.' }
$oldCache='runs/val/mmd-test1000-candidates-v1/candidates'
$newCache="$root/e1-$E1JobId/candidates"
$r0="runs/rgbdt/mmd-r8-e1-R0-full-$E1JobId-train/weights/last.pt"
$b2="runs/rgbdt/mmd-r8-e1-B2Long-full-$E1JobId-train/weights/last.pt"
function Assert-GpuIdle {
    $active=@(Get-ScheduledTask | Where-Object { $_.State -eq 'Running' -and $_.TaskName -like 'MMD-*' -and $_.TaskName -notin @($task,'MMD-R8-E0-CPU') })
    $gpuPids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object {[int]$_})
    $busy=@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object {$_.Id -in $gpuPids})
    if($active.Count -or $busy.Count) { throw 'Another GPU workload is active; wait for it to complete.' }
}
if($Mode -eq 'Start') {
    Assert-GpuIdle
    Get-Item -LiteralPath @($python,$r0,$b2,$R1Checkpoint,$TestZip,$oldCache,$R1CacheRoot) | Out-Null
    $TestZip=(Get-Item -LiteralPath $TestZip).FullName
    New-Item -ItemType Directory -Path $job | Out-Null
    $engine=(Get-Process -Id $PID).Path
    $arg='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -E1JobId {1} -JobId {2} -TestZip "{3}" -R1Checkpoint "{4}" -R1CacheRoot "{5}"' -f $PSCommandPath,$E1JobId,$JobId,$TestZip,$R1Checkpoint,$R1CacheRoot
    $action=New-ScheduledTaskAction -Execute $engine -Argument $arg -WorkingDirectory $PSScriptRoot
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Set-Content $pointer -Value $JobId -Encoding utf8
    Start-ScheduledTask -TaskName $task
    "F3 started: $JobId; logs: $job; final exit: $job/exit_code.txt"
    exit 0
}
function Publish([string]$State) {
    @{state=$State;job_id=$JobId;e1_job=$E1JobId;output="$job/F3"} | ConvertTo-Json | Set-Content "$job/status.json" -Encoding utf8
}
function Stage([string]$Name,[string[]]$Arguments) {
    if(Test-Path "$job/stop.requested") { throw 'User requested stop.' }
    Publish $Name
    $log="$job/$Name"
    New-Item -ItemType Directory -Path $log | Out-Null
    $child=Invoke-R5AChildProcess -PythonPath $python -PythonArgs (@('r8_f3.py')+$Arguments) -WorkingDirectory $PSScriptRoot -StdoutPath "$log/stdout.log" -StderrPath "$log/stderr.log" -PollSeconds 30
    Set-Content "$log/exit_code.txt" -Value $child.Code -Encoding ascii
    $child | ConvertTo-Json -Depth 5 | Set-Content "$log/process.json" -Encoding utf8
    if($child.Code -ne 0 -or !$child.CleanupOk) { throw "Stage $Name failed: $($child.Code)" }
}
$code=1
$mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU'); $owned=$false; $awake=$false
try {
    try { $owned=$mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owned=$true }
    if(!$owned) { throw 'Another workload holds the shared GPU lock.' }
    Assert-GpuIdle
    Add-Type -Name Power -Namespace MmdR8F3 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if([MmdR8F3.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Failed to prevent idle sleep.' }
    $awake=$true
    $common=@('--r0-checkpoint',$r0,'--b2long-checkpoint',$b2,'--r1-checkpoint',$R1Checkpoint,'--r1-cache-root',$R1CacheRoot,
        '--dataset','datasets/Test1000','--old-cache-root',$oldCache,'--new-cache-root',$newCache,'--test-zip',$TestZip)
    Stage 'preflight' (@('preflight')+$common)
    Stage 'collect' @('collect','--r0-checkpoint',$r0,'--b2long-checkpoint',$b2,'--dataset','datasets/Test1000','--cache-root',$newCache,'--stop-file',"$job/stop.requested")
    Stage 'pack' (@('pack','--output',"$job/F3")+$common)
    Stage 'verify' (@('verify','--result-dir',"$job/F3")+$common)
    Stage 'project-version' (@('pack-project','--result-dir',"$job/F3",'--output',"$job/F3/project_version.zip")+$common)
    $code=0
} catch { $_ | Out-String | Set-Content "$job/failure.txt" -Encoding utf8
    if(Test-Path "$job/stop.requested") { $code=75 }
} finally {
    Set-Content "$job/exit_code.txt" -Value $code -Encoding ascii
    Publish $(if($code -eq 0){'completed'}elseif($code -eq 75){'stopped'}else{'failed'})
    if($awake) { [void][MmdR8F3.Power]::SetThreadExecutionState(2147483648) }
    if($owned) { $mutex.ReleaseMutex() }; $mutex.Dispose()
}
"F3 final exit code: $code; logs: $job"
exit $code
