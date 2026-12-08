# R26 detached local execution; workloads write directly to separate logs.
#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Start','Run','Status')][string]$Mode,
    [Parameter(Mandatory)][ValidateSet('prepare','smoke','run','score','finalize')][string]$Phase,
    [ValidatePattern('^runs/val/mmd-r26(?:[-/][a-zA-Z0-9_]+)*$')][string]$Output='runs/val/mmd-r26',
    [string]$Config='mmd_r26.json',
    [ValidateSet('A','B')][string]$Arch='A',
    [string]$Case,
    [string]$PythonPath='C:/Users/96451/.conda/envs/fusion/python.exe',
    [string]$AttemptLog
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$digest=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($Output))).Substring(0,16)
$taskName="MMD-R26-$digest"
$logBase=Join-Path $Output "logs/$Phase"
$pointer=Join-Path $logBase 'current_attempt.txt'
function Quote-Argument([string]$Value) {
    # All launcher values are literal Windows paths/tokens without embedded quotes.
    if($Value.Contains('"')) { throw 'Embedded quote in launcher argument' }
    return '"'+$Value.TrimEnd('\')+'"'
}
if($Mode -eq 'Status') {
    $task=Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    $state=if($task){[string]$task.State}else{'NotRegistered'}
    $path=if(Test-Path -LiteralPath $pointer){(Get-Content -LiteralPath $pointer -Raw).Trim()}else{$null}
    "Launch status: $state; logs: $path/stdout.log, $path/stderr.log"
    if($path -and (Test-Path "$path/exit_code.txt")){"Workload exit code: $((Get-Content "$path/exit_code.txt" -Raw).Trim())"}
    exit 0
}
if($Mode -eq 'Start') {
    $task=Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if($task -and $task.State -in @('Running','Queued')){throw 'R26 task already active'}
    $name='attempt-{0}-{1}' -f [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'),([guid]::NewGuid().ToString('N').Substring(0,8))
    $path=Join-Path $logBase $name
    New-Item -ItemType Directory -Path $path -Force | Out-Null
    $path=(Resolve-Path $path).Path
    Set-Content -LiteralPath $pointer -Value $path -Encoding utf8
    $arguments=@('-NoProfile','-NonInteractive','-WindowStyle','Hidden','-ExecutionPolicy','Bypass','-File',$PSCommandPath,
        '-Mode','Run','-Phase',$Phase,'-Output',$Output,'-Config',$Config,'-Arch',$Arch,'-PythonPath',$PythonPath,'-AttemptLog',$path)
    if($Case){$arguments+=@('-Case',$Case)}
    $line=($arguments | ForEach-Object {Quote-Argument ([string]$_)}) -join ' '
    $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument $line -WorkingDirectory $PSScriptRoot
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    "Launch status: Launched R26 $Phase ($taskName); logs: $path/stdout.log, $path/stderr.log; exit: $path/exit_code.txt"
    exit 0
}
if(!$AttemptLog -or !(Test-Path -LiteralPath $AttemptLog)){throw 'Run requires the Start-created attempt directory'}
. (Join-Path $PSScriptRoot 'r5a_windows_process.ps1')
$mutex=$null; $owned=$false; $awake=$false; $code=80
try {
    Add-Type -Name Power -Namespace MmdR26 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if([MmdR26.Power]::SetThreadExecutionState([uint32]2147483649) -eq 0){throw 'Unable to prevent idle system sleep'}
    $awake=$true
    @{system_required=$true;display_required=$false;permanent_power_settings_changed=$false;pid=$PID;started_utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content "$AttemptLog/power.json"
    if($Phase -in @('smoke','run')) {
        $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
        try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
        if(!$owned){throw 'Another MMD workload holds the shared GPU mutex'}
        try{& nvidia-smi 2>&1 | Out-String | Set-Content "$AttemptLog/gpu_diagnostic.txt"}catch{"$_" | Set-Content "$AttemptLog/gpu_diagnostic.txt"}
    }
    $env:PYTHONUTF8='1'; $env:PYTHONPATH=$PSScriptRoot
    $args=@((Join-Path $PSScriptRoot 'r26_pipeline.py'),$Phase,'--config',$Config,'--output',$Output,'--arch',$Arch)
    if($Case){$args+=@('--mode',$Case)}
    $result=Invoke-R5AChildProcess -PythonPath $PythonPath -PythonArgs $args -WorkingDirectory $PSScriptRoot `
        -StdoutPath "$AttemptLog/stdout.log" -StderrPath "$AttemptLog/stderr.log" -PollSeconds 10
    $code=[int]$result.Code
    $result | ConvertTo-Json -Depth 6 | Set-Content "$AttemptLog/process.json"
}catch{
    $_ | Out-String | Set-Content "$AttemptLog/launcher_failure.txt"
}finally{
    if($awake){[void][MmdR26.Power]::SetThreadExecutionState([uint32]2147483648)}
    if($owned){$mutex.ReleaseMutex()}; if($mutex){$mutex.Dispose()}
    Set-Content "$AttemptLog/exit_code.txt" -Value $code -Encoding ascii
}
exit $code
