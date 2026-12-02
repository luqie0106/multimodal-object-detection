#Requires -Version 7.0
# C1 only. The caller owns route selection after R33. No watcher, trigger or automatic retry.
param(
    [Parameter(Mandatory)][ValidateSet('Prepare','Start','Run','Status','Wait','Stop')][string]$Mode,
    [switch]$GpuAuthorized, [switch]$Resume,
    [ValidatePattern('^attempt-\d{8}T\d{9}Z-[0-9a-f]{8}$')][string]$Attempt
)
$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'
Set-Location -LiteralPath $PSScriptRoot
$root=Join-Path $PSScriptRoot 'runs/ops/r34-x-full'
$py=Join-Path $PSScriptRoot '.r11-envs/deim/Scripts/python.exe'
$worker=Join-Path $PSScriptRoot 'r34_x_full.py'
$pointer="$root/current_attempt.txt"; $ready="$root/cpu/ready.json"; $task='MMD-R34-X-Train2000'
. "$PSScriptRoot/r5a_windows_process.ps1"
function Write-Record($file,$obj){
    [IO.File]::WriteAllText("$file.tmp", (ConvertTo-Json -InputObject $obj -Depth 10)+"`n")
    [IO.File]::Move("$file.tmp",$file,$true)
}
function Fresh-Id { 'attempt-{0}-{1}' -f [datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'),([guid]::NewGuid().ToString('N').Substring(0,8)) }
function Now-Unix { [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() }
function Get-Sha($file) { (Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLowerInvariant() }
function Active-Tasks { Get-ScheduledTask | Where-Object {$_.TaskName -like 'MMD*' -and $_.TaskName -ne $task -and $_.State -in @('Running','Queued')} | ForEach-Object TaskName }
function Set-Environment($threads){
    $env:PYTHONUTF8='1'; $env:PYTHONPATH=$PSScriptRoot
    foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')){
        [Environment]::SetEnvironmentVariable($n,[string]$threads,'Process')
    }
}

if($Mode -eq 'Prepare'){
    if($GpuAuthorized -or $Resume -or $Attempt){throw 'Prepare is a separate CPU-only operation'}
    & "$PSScriptRoot/run_mmd_r34_stage_windows.ps1" -Mode Start -Stage prepare
    exit $LASTEXITCODE
}
if($Mode -in @('Status','Wait','Stop')){
    if(!$Attempt){$Attempt=(Get-Content -LiteralPath $pointer -Raw).Trim()}
    if($Attempt -notmatch '^attempt-\d{8}T\d{9}Z-[0-9a-f]{8}$'){throw 'Missing or invalid attempt'}
    $dir="$root/attempts/$Attempt"; $exitFile="$dir/exit_code.txt"; $logs="$dir/{smoke,fit}/{stdout,stderr}.log"
    if(!(Test-Path -LiteralPath "$dir/request.json")){throw 'Unknown R34 attempt'}
    if($Mode -eq 'Stop' -and !(Test-Path $exitFile)){
        [IO.File]::WriteAllText("$dir/stop.requested",'pause at committed epoch')
        "Launch status: pause requested; logs: $logs"; exit 0
    }
    if($Mode -eq 'Wait'){
        $watch=[IO.FileSystemWatcher]::new($dir,'exit_code.txt'); $watch.EnableRaisingEvents=$true
        try {
            while(!(Test-Path -LiteralPath $exitFile)){
                $event=$watch.WaitForChanged([IO.WatcherChangeTypes]::All,60000)
                if($event.TimedOut -and !(Test-Path $exitFile) -and
                   ((Get-ScheduledTask -TaskName $task).State -notin @('Running','Queued') -or (Get-Content $pointer -Raw).Trim() -ne $Attempt)){
                    throw "Attempt ended without exit record; logs: $logs"
                }
            }
        } finally {$watch.Dispose()}
    }
    if(Test-Path $exitFile){$rc=[int](Get-Content $exitFile -Raw); "Workload exit code: $rc; logs: $logs"; exit $rc}
    "Launch status: $((Get-ScheduledTask -TaskName $task).State); logs: $logs"; exit 0
}

if($Mode -eq 'Start'){
    if(!$GpuAuthorized -or $Attempt){throw 'Start requires -GpuAuthorized and creates its own attempt'}
    $rcpt=Get-Content -LiteralPath $ready -Raw | ConvertFrom-Json
    if($rcpt.passed -ne $true -or $rcpt.cuda_initialized -ne $false){throw 'Run CPU Prepare first'}
    $null=New-Item -ItemType Directory -Path "$root/attempts" -Force
    $lock=[IO.File]::Open("$root/start.lock",'OpenOrCreate','ReadWrite','None')
    try {
        $state=(Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue).State
        if($state -in @('Running','Queued') -or @(Active-Tasks).Count){throw 'Another MMD task is active; no R34 job queued'}
        if(Test-Path "$root/train/complete.json"){throw 'Final100 already published'}
        if((Test-Path "$root/train") -ne [bool]$Resume){throw 'Existing training directory requires -Resume; a fresh run does not'}
        $Attempt=Fresh-Id; $dir="$root/attempts/$Attempt"; $null=New-Item -ItemType Directory -Path $dir
        Write-Record "$dir/request.json" @{attempt=$Attempt;gpu_authorized=$true;resume=[bool]$Resume;ready_sha256=Get-Sha $ready}
        [IO.File]::WriteAllText("$pointer.tmp",$Attempt); [IO.File]::Move("$pointer.tmp",$pointer,$true)
        try {
            $argv=@('-NoProfile','-NonInteractive','-WindowStyle','Hidden','-File',$PSCommandPath,'-Mode','Run','-Attempt',$Attempt)
            $line=($argv | ForEach-Object {ConvertTo-R5AWindowsArgument ([string]$_)}) -join ' '
            $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument $line -WorkingDirectory $PSScriptRoot
            $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
            $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::FromHours(50)) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
            Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
            Start-ScheduledTask -TaskName $task
        } catch {Write-Record "$dir/exit_code.txt" 80; throw}
        "Launch status: started $task; logs: $dir/{smoke,fit}/{stdout,stderr}.log; exit: $dir/exit_code.txt"
    } finally {$lock.Dispose()}
    exit 0
}
if(!$Attempt){throw 'Run requires a Start-created attempt'}
$dir="$root/attempts/$Attempt"; $req=Get-Content -LiteralPath "$dir/request.json" -Raw | ConvertFrom-Json
if($req.attempt -cne $Attempt -or $req.gpu_authorized -ne $true){throw 'Invalid GPU request'}
$null=New-Item -ItemType File -Path "$dir/run.started"  # prevent replay by clicking old registered task
$mutex=$null; $lock=$null; $owned=$false; $awake=$false; $code=80
# Reserve 2 minutes for bounded Job Object cleanup and the durable exit record before Task Scheduler's cap.
$deadline=(Now-Unix)+50*3600-120
try {
    $lock=[IO.File]::Open("$root/run.lock",'OpenOrCreate','ReadWrite','None')
    if((Get-Sha $ready) -cne $req.ready_sha256){throw 'CPU receipt changed after Start'}
    $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
    try {$owned=$mutex.WaitOne(0)} catch [Threading.AbandonedMutexException] {$owned=$true}
    if(!$owned){throw 'GPU mutex busy'}
    . "$PSScriptRoot/r18_windows_gpu.ps1"
    Add-Type -Name Power -Namespace MmdR34 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if(![MmdR34.Power]::SetThreadExecutionState([uint32]2147483649)){throw 'Temporary SYSTEM_REQUIRED failed'}; $awake=$true
    Set-Environment 2; $env:CUDA_VISIBLE_DEVICES='0'
    foreach($stage in @('smoke','fit')){
        $sd="$dir/$stage"; $null=New-Item -ItemType Directory -Path $sd
        if(Test-Path "$dir/stop.requested"){$code=75; throw 'Pause requested'}
        # Zero-wait cross-session guard, before spawning our own venv Python processes.
        $busy=@(Active-Tasks); $python=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -OperationTimeoutSec 10 | ForEach-Object ProcessId)
        $gpu=@(Get-R18BlockingGpuProcesses)
        Write-Record "$sd/admission.json" @{tasks=$busy;python=$python;blocking_gpu=$gpu}
        if($busy.Count -or $python.Count -or $gpu.Count){throw 'GPU not exclusive; see admission.json'}
        $argv=@($worker,$stage,'--attempt',$Attempt); $until=$deadline
        if($stage -eq 'smoke'){$until=[Math]::Min($deadline,((Now-Unix)+1800))}
        elseif($req.resume){$argv+='--resume'}
        $result=Invoke-R5AChildProcess -PythonPath $py -PythonArgs $argv -WorkingDirectory $PSScriptRoot `
            -StdoutPath "$sd/stdout.log" -StderrPath "$sd/stderr.log" -DeadlineUtc $until -PollSeconds 10
        Write-Record "$sd/process.json" $result
        $stageCode=if(!$result.CleanupOk -or $result.ActiveProcessesAfterCleanup -ne 0){81}elseif($result.TimedOut){75}else{[int]$result.Code}
        Write-Record "$sd/exit_code.txt" $stageCode
        if($stageCode -ne 0){$code=$stageCode; throw "Stage $stage failed"}
        if($stage -eq 'smoke'){
            $smoke=Get-Content -LiteralPath "$dir/smoke.json" -Raw | ConvertFrom-Json
            if($smoke.passed -ne $true -or $smoke.attempt -cne $Attempt -or $smoke.ready_sha256 -cne $req.ready_sha256){throw 'Missing/stale smoke receipt'}
        } elseif(!(Test-Path "$root/train/complete.json")){throw 'Fit returned without committed Final100'}
    }
    $code=0
} catch {
    ($_ | Out-String) | Set-Content -LiteralPath "$dir/launcher_failure.txt"
} finally {
    if($owned){$mutex.ReleaseMutex()}; if($mutex){$mutex.Dispose()}
    if($awake){[void][MmdR34.Power]::SetThreadExecutionState([uint32]2147483648)}
    if($lock){$lock.Dispose()}; Write-Record "$dir/exit_code.txt" $code
}
exit $code
