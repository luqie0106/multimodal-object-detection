#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Start','Recover','Run','Status','Stop')][string]$Mode,
    [ValidateSet('Start','Recover')][string]$Kind,
    [ValidateSet('replace-r0-w1','add-w1','add-w0.5')][string]$Variant,
    [switch]$ConfirmSelection,
    [string]$E0Result,
    [string]$TestZip,
    [ValidatePattern('^\d{8}-\d{6}$')][string]$JobId
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
. "$PSScriptRoot/r5a_windows_process.ps1"
$root='runs/val/mmd-r8-rt-submit'
$source='runs/val/mmd-r7-rtdetr-jobs/job-20261126-101940'
$cache="$root/source-20261126-101940/candidate-export"
$task='MMD-R8-RT-Submit'
$pointer="$root/current-job.txt"
$python='C:\Users\96451\.conda\envs\fusion\python.exe'
if(!$JobId -and $Mode -in @('Start','Recover')) { $JobId=Get-Date -Format 'yyyyMMdd-HHmmss' }
if(!$JobId -and (Test-Path $pointer)) { $JobId=(Get-Content $pointer -Raw).Trim() }
if(!$JobId) { throw 'Provide -JobId or launch a submission preparation first.' }
$job="$root/job-$JobId"
if($Mode -eq 'Status') {
    Get-Content "$job/status.json"
    if(Test-Path "$job/exit_code.txt") { "Final exit code: $((Get-Content "$job/exit_code.txt" -Raw).Trim())" }
    "Logs: $job"
    exit 0
}
if($Mode -eq 'Stop') {
    if(!(Test-Path $job)) { throw 'Unknown job.' }
    Set-Content "$job/stop.requested" -Value stop -Encoding ascii
    "Cooperative stop requested: $job/stop.requested"
    exit 0
}
if(!$Variant -or !$ConfirmSelection -or !$E0Result -or !$TestZip) {
    throw 'Provide explicit -Variant, -ConfirmSelection, -E0Result and -TestZip after reviewing E0 with the user.'
}
function Assert-GpuIdle {
    $active=@(Get-ScheduledTask | Where-Object { $_.State -eq 'Running' -and $_.TaskName -like 'MMD-*' -and $_.TaskName -notin @($task,'MMD-R8-E0-CPU') })
    $gpuPids=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid' | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object {[int]$_})
    $busy=@(Get-Process -Name 'python*' -ErrorAction SilentlyContinue | Where-Object {$_.Id -in $gpuPids})
    if($active.Count -or $busy.Count) { throw 'Another GPU workload is active. Do not interrupt it.' }
}
if($Mode -in @('Start','Recover')) {
    if($Mode -eq 'Start') { Assert-GpuIdle }
    if($Mode -eq 'Recover' -and !(Test-Path "$cache/report.json")) { throw 'CPU recovery requires the completed RT Test1000 candidate cache.' }
    $scheduled=Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
    if($scheduled -and $scheduled.State -eq 'Running') { throw 'RT submission preparation is already running.' }
    Get-Item -LiteralPath @($python,$E0Result,$TestZip) | Out-Null
    $E0Result=(Get-Item -LiteralPath $E0Result).FullName
    $TestZip=(Get-Item -LiteralPath $TestZip).FullName
    New-Item -ItemType Directory -Path $job | Out-Null
    $engine=(Get-Process -Id $PID).Path
    $arg='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -Kind {1} -JobId {2} -Variant {3} -ConfirmSelection -E0Result "{4}" -TestZip "{5}"' -f $PSCommandPath,$Mode,$JobId,$Variant,$E0Result,$TestZip
    $action=New-ScheduledTaskAction -Execute $engine -Argument $arg -WorkingDirectory $PSScriptRoot
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Set-Content $pointer -Value $JobId -Encoding utf8
    Start-ScheduledTask -TaskName $task
    "RT submission preparation started ($Mode): $JobId; logs: $job; final exit: $job/exit_code.txt"
    exit 0
}
if(!$Kind) { throw 'Internal Run requires -Kind.' }
function Publish([string]$State) {
    @{state=$State;job_id=$JobId;kind=$Kind;variant=$Variant;rt_source_job='20261126-101940';output="$job/$Variant";cache=$cache} | ConvertTo-Json | Set-Content "$job/status.json" -Encoding utf8
}
function Stage([string]$Name,[string[]]$Arguments) {
    if(Test-Path "$job/stop.requested") { throw 'User requested stop.' }
    Publish $Name
    $log="$job/$Name"
    New-Item -ItemType Directory -Path $log | Out-Null
    $child=Invoke-R5AChildProcess -PythonPath $python -PythonArgs (@('r8_rt_submission.py')+$Arguments) -WorkingDirectory $PSScriptRoot -StdoutPath "$log/stdout.log" -StderrPath "$log/stderr.log" -PollSeconds 30
    Set-Content "$log/exit_code.txt" -Value $child.Code -Encoding ascii
    $child | ConvertTo-Json -Depth 5 | Set-Content "$log/process.json" -Encoding utf8
    if($child.Code -ne 0 -or !$child.CleanupOk) { throw "Stage $Name failed: $($child.Code)" }
}
$code=1; $owned=$false; $awake=$false
$mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
try {
    if($Kind -eq 'Start') {
        try { $owned=$mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owned=$true }
        if(!$owned) { throw 'Another workload holds the shared GPU lock.' }
        Assert-GpuIdle
        Add-Type -Name Power -Namespace MmdR8RT -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
        if([MmdR8RT.Power]::SetThreadExecutionState(2147483649) -eq 0) { throw 'Failed to prevent idle sleep.' }
        $awake=$true
    }
    $attempts=@(Get-ChildItem -LiteralPath $source -Directory | Where-Object {$_.Name -match '^train-attempt-\d+$'} | Sort-Object {[int]($_.Name -replace '^train-attempt-','')} -Descending)
    if(!$attempts.Count) { throw 'Missing original training attempt evidence.' }
    $exitFile=Join-Path $attempts[0].FullName 'exit_code.txt'
    $common=@('--variant',$Variant,'--confirm-selection','--e0-result',$E0Result,'--test-zip',$TestZip,'--training-exit',$exitFile,'--rt-cache',$cache,'--result-dir',"$job/$Variant",'--stop-file',"$job/stop.requested")
    Stage 'preflight' (@('preflight')+$common)
    # Recover has no route to inference, even when the candidate cache is missing/invalid.
    if($Kind -eq 'Start') { Stage 'collect' (@('collect')+$common) }
    Stage 'pack' (@('pack')+$common)
    Stage 'verify' (@('verify')+$common)
    Stage 'project-version' (@('project')+$common)
    $code=0
} catch { $_ | Out-String | Set-Content "$job/failure.txt" -Encoding utf8
    if(Test-Path "$job/stop.requested") { $code=75 }
} finally {
    Set-Content "$job/exit_code.txt" -Value $code -Encoding ascii
    Publish $(if($code -eq 0){'completed'}elseif($code -eq 75){'stopped'}else{'failed'})
    if($awake) { [void][MmdR8RT.Power]::SetThreadExecutionState(2147483648) }
    if($owned) { $mutex.ReleaseMutex() }; $mutex.Dispose()
}
"RT submission preparation final exit code: $code; logs: $job"
exit $code
