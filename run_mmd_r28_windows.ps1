# R28 local task with direct logs, shared GPU exclusion and temporary sleep inhibition.
#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Start','Run','Wait','Status','Stop')][string]$Mode,
    [ValidateSet('prepare','smoke','formal','trial','managed')][string]$Phase='prepare',
    [ValidatePattern('^mmd-r28-[A-Za-z0-9_.-]+$')][string]$Name='mmd-r28-x-1024',
    [string]$Config='mmd_r28_deimv2_x.json',
    [switch]$GpuAuthorized,
    [switch]$Resume,
    [string]$AttemptLog
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$root=Join-Path $PSScriptRoot "runs/ops/r28-jobs/$Name/$Phase"
$pointer=Join-Path $root 'current_attempt.txt'
$taskName="MMD-R28-$Name"
$task=Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if($Mode -in @('Status','Wait','Stop')) {
    if(!(Test-Path $pointer)){throw 'No launched attempt'}
    $path=(Get-Content -LiteralPath $pointer -Raw).Trim()
    if($Mode -eq 'Stop') {
        Set-Content "runs/ops/r28-jobs/$Name/stop.requested" -Value 'epoch-boundary pause' -Encoding ascii
        "Launch status: stop requested; logs: $path/stdout.log, $path/stderr.log"
        exit 0
    }
    if($Mode -eq 'Wait') {
        # Kernel filesystem event wait: no training-metric or process polling.
        $watch=[IO.FileSystemWatcher]::new($path,'exit_code.txt')
        $watch.EnableRaisingEvents=$true
        try {
            while(!(Test-Path "$path/exit_code.txt")) {
                [void]$watch.WaitForChanged([IO.WatcherChangeTypes]::All,60000)
                $latest=(Get-Content -LiteralPath $pointer -Raw).Trim()
                if($latest -ne $path){throw 'Attempt changed while waiting; bind to the new attempt explicitly'}
            }
        } finally {$watch.Dispose()}
    }
    "Launch status: $($task.State); logs: $path/stdout.log, $path/stderr.log"
    if(Test-Path "$path/exit_code.txt") {
        $code=[int](Get-Content "$path/exit_code.txt" -Raw).Trim()
        "Workload exit code: $code"
        exit $code
    }
    exit 0
}
if($Phase -ne 'prepare' -and !$GpuAuthorized){throw 'CUDA requires explicit user GPU authorization'}
if($Mode -eq 'Start') {
    if($task -and $task.State -in @('Running','Queued')){throw 'R28 task already active'}
    $attempt='attempt-{0}-{1}' -f [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'),([guid]::NewGuid().ToString('N').Substring(0,8))
    $path=Join-Path $root $attempt
    New-Item -ItemType Directory -Path $path -Force | Out-Null
    Set-Content -LiteralPath $pointer -Value $path -Encoding utf8
    . (Join-Path $PSScriptRoot 'r5a_windows_process.ps1')
    $arguments=@('-NoProfile','-NonInteractive','-WindowStyle','Hidden','-File',$PSCommandPath,
        '-Mode','Run','-Phase',$Phase,'-Name',$Name,'-Config',$Config,'-AttemptLog',$path)
    if($GpuAuthorized){$arguments+='-GpuAuthorized'}
    if($Resume){$arguments+='-Resume'}
    $line=($arguments | ForEach-Object {ConvertTo-R5AWindowsArgument ([string]$_)}) -join ' '
    $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument $line -WorkingDirectory $PSScriptRoot
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    "Launch status: launched $taskName $Phase; logs: $path/stdout.log, $path/stderr.log; exit: $path/exit_code.txt"
    exit 0
}
if(!$AttemptLog -or !(Test-Path $AttemptLog)){throw 'Run requires Start-created attempt'}
. (Join-Path $PSScriptRoot 'r5a_windows_process.ps1')
$mutex=$null; $owned=$false; $awake=$false; $code=80
try {
    Add-Type -Name Power -Namespace MmdR28 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if([MmdR28.Power]::SetThreadExecutionState([uint32]2147483649) -eq 0){throw 'Temporary SYSTEM_REQUIRED failed'}
    $awake=$true
    @{system_required=$true;display_required=$false;permanent_power_settings_changed=$false;pid=$PID} | ConvertTo-Json | Set-Content "$AttemptLog/power.json"
    if($Phase -ne 'prepare') {
        $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
        try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
        if(!$owned){throw 'Another MMD workload holds the GPU mutex'}
        # Cross-session/task guard also catches project launchers in another logon session.
        $busy=@(Get-ScheduledTask -TaskName 'MMD*' | Where-Object {
            $_.State -eq 'Running' -and $_.TaskName -ne $taskName -and
            !($_.Actions.Count -eq 1 -and $_.Actions[0].Arguments -match '(?i)(?:^|[\\/])r29_astra_cpu_job\.ps1"?(?:\s|$)')
        })
        if($busy.Count){throw 'Another MMD local task is running'}
        # This guard deliberately runs BEFORE Invoke-R5AChildProcess creates our Python.
        # Windows venv python.exe launchers remain as resident parents. Do not move
        # this check after spawn or count our own launcher pair as a competing job.
        $pythonProcesses=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -OperationTimeoutSec 10)
        $allowedCpu=@();$blocked=@()
        foreach($proc in $pythonProcesses) {
            $cpuOnly=$proc.ExecutablePath -ieq 'C:\Users\96451\.conda\envs\fusion\python.exe' -and
                $proc.CommandLine -match '(?i)^"?C:[\\/]Users[\\/]96451[\\/]\.conda[\\/]envs[\\/]fusion[\\/]python\.exe"?\s+(?:r29_astra_b\.py\s+(?:prepare|architectures|learn|finalize)|r29_astra_supplement\.py)\s*$'
            if($cpuOnly) {
                $parent=Get-CimInstance Win32_Process -Filter "ProcessId=$($proc.ParentProcessId)" -OperationTimeoutSec 10
                $cpuOnly=$parent.Name -in @('powershell.exe','pwsh.exe') -and
                    $parent.CommandLine -match '(?i)(?:^|[\\/])r29_astra_cpu_job\.ps1"?(?:\s|$)' -and
                    (Get-Process -Id $proc.ProcessId).PriorityClass -eq 'BelowNormal'
            }
            if($cpuOnly){$allowedCpu+=$proc}else{$blocked+=$proc}
        }
        $compute=@(Invoke-R5ANvidiaQuery '--query-compute-apps=pid,process_name,used_gpu_memory')
        $desktop=@('SearchHost.exe','StartMenuExperienceHost.exe','NVIDIA Overlay.exe','ApplicationFrameHost.exe','RtkUWP.exe','explorer.exe','dwm.exe','TextInputHost.exe','Taskmgr.exe','WindowsTerminal.exe','ShellHost.exe')
        $unknownCompute=@($compute | Where-Object {$parts=$_ -split ',\s*';$parts.Count -ge 2 -and [IO.Path]::GetFileName($parts[1].Trim()) -notin $desktop})
        @{allowed_cpu=$allowedCpu;blocked_python=$blocked;compute=$compute;unknown_compute=$unknownCompute} | ConvertTo-Json -Depth 5 | Set-Content "$AttemptLog/process_admission.json"
        if($blocked.Count -or $unknownCompute.Count){throw 'Competing or unidentified GPU-capable workload; see process_admission.json'}
        @(Invoke-R5ANvidiaQuery '--query-gpu=name,memory.total,memory.used,driver_version') | Set-Content "$AttemptLog/gpu.txt"
    }
    $env:PYTHONUTF8='1';$env:PYTHONPATH=$PSScriptRoot
    $env:OMP_NUM_THREADS='2';$env:MKL_NUM_THREADS='2';$env:OPENBLAS_NUM_THREADS='2'
    if($Phase -eq 'prepare'){$env:CUDA_VISIBLE_DEVICES='-1'}else{Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue}
    $py=Join-Path $PSScriptRoot '.r11-envs/deim/Scripts/python.exe'
    $runner=if($Phase -in @('trial','managed')){'r28_control.py'}else{'r28_pipeline.py'}
    $arguments=@((Join-Path $PSScriptRoot $runner),$Phase,'--config',$Config,'--name',$Name)
    if($Resume){$arguments+='--resume'}
    $result=Invoke-R5AChildProcess -PythonPath $py -PythonArgs $arguments -WorkingDirectory $PSScriptRoot `
        -StdoutPath "$AttemptLog/stdout.log" -StderrPath "$AttemptLog/stderr.log" -PollSeconds 60
    $result | ConvertTo-Json -Depth 6 | Set-Content "$AttemptLog/process.json"
    $code=if($result.CleanupOk){[int]$result.Code}else{81}
}catch{
    $_ | Out-String | Set-Content "$AttemptLog/launcher_failure.txt"
}finally{
    if($awake){[void][MmdR28.Power]::SetThreadExecutionState([uint32]2147483648)}
    if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}
    Set-Content "$AttemptLog/exit_code.tmp" -Value $code -Encoding ascii
    Move-Item "$AttemptLog/exit_code.tmp" "$AttemptLog/exit_code.txt" -Force
}
exit $code
