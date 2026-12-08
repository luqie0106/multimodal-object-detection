#Requires -Version 7.0
# Manual Start only; no trigger, watcher, queue, parameter fallback or automatic retry.
param(
    [Parameter(Mandatory)][ValidateSet('Prepare','Start','Run','Status','Wait','Stop')][string]$Mode,
    [switch]$GpuAuthorized, [switch]$R34EntireProductionCompleted, [switch]$Resume,
    [ValidatePattern('^attempt-\d{8}T\d{9}Z-[0-9a-f]{8}$')][string]$Attempt,
    [string]$FusionPython='C:/Users/96451/.conda/envs/fusion/python.exe',
    [string]$BaselineSpec
)
$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'
Set-Location -LiteralPath $PSScriptRoot
$root=Join-Path $PSScriptRoot 'runs/ops/r38-c3'
$deim=Join-Path $PSScriptRoot '.r11-envs/deim/Scripts/python.exe'
$task='MMD-R38-C3-X'; $pointer="$root/current_attempt.txt"; $ready="$root/cpu/ready.json"
. "$PSScriptRoot/r5a_windows_process.ps1"
function Record($path,$obj){
    [IO.File]::WriteAllText("$path.tmp",(ConvertTo-Json -InputObject $obj -Depth 12)+"`n")
    [IO.File]::Move("$path.tmp",$path,$true)
}
function Sha($path){(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()}
function Active-Tasks {Get-ScheduledTask | Where-Object {$_.TaskName -like 'MMD*' -and $_.TaskName -ne $task -and $_.State -in @('Running','Queued')} | ForEach-Object TaskName}
function Environment {
    $env:PYTHONUTF8='1';$env:PYTHONPATH=$PSScriptRoot
    foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')){
        [Environment]::SetEnvironmentVariable($n,'2','Process')
    }
}
if($Mode -eq 'Prepare'){
    if($GpuAuthorized -or $Resume -or $Attempt -or $R34EntireProductionCompleted){throw 'Prepare is CPU-only'}
    $null=New-Item -ItemType Directory -Path "$root/cpu" -Force
    Environment; $env:CUDA_VISIBLE_DEVICES='-1'
    $stamp=[datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'); $dir="$root/cpu/prepare-$stamp"
    $null=New-Item -ItemType Directory -Path $dir
    $env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1'
    $r=Invoke-R5AChildProcess -PythonPath $deim -PythonArgs @('r38_train.py','prepare-loader') -WorkingDirectory $PSScriptRoot `
        -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -DeadlineUtc ([DateTimeOffset]::UtcNow.AddHours(2).ToUnixTimeSeconds()) -PollSeconds 10
    Record "$dir/process.json" $r
    $rc=if(!$r.CleanupOk -or $r.ActiveProcessesAfterCleanup -ne 0){81}elseif($r.TimedOut){75}else{[int]$r.Code}
    Record "$dir/exit_code.txt" $rc
    "Workload exit code: $rc; logs: $dir/{stdout,stderr}.log"; exit $rc
}
if($Mode -in @('Status','Wait','Stop')){
    if(!$Attempt){$Attempt=(Get-Content -LiteralPath $pointer -Raw).Trim()}
    if($Attempt -notmatch '^attempt-\d{8}T\d{9}Z-[0-9a-f]{8}$'){throw 'Invalid attempt'}
    $dir="$root/attempts/$Attempt"; $exitFile="$dir/exit_code.txt"
    if(!(Test-Path "$dir/request.json")){throw 'Unknown R38 attempt'}
    if($Mode -eq 'Stop' -and !(Test-Path $exitFile)){
        [IO.File]::WriteAllText("$dir/stop.requested",'pause at committed epoch')
        "Launch status: pause requested; logs: $dir"; exit 0
    }
    if($Mode -eq 'Wait'){
        $watch=[IO.FileSystemWatcher]::new($dir,'exit_code.txt');$watch.EnableRaisingEvents=$true
        try {while(!(Test-Path $exitFile)){
            $event=$watch.WaitForChanged([IO.WatcherChangeTypes]::All,60000)
            if($event.TimedOut -and !(Test-Path $exitFile) -and (Get-ScheduledTask -TaskName $task).State -notin @('Running','Queued')){throw "Task ended without exit record; logs: $dir"}
        }} finally {$watch.Dispose()}
    }
    if(Test-Path $exitFile){$rc=[int](Get-Content $exitFile -Raw);"Workload exit code: $rc; logs: $dir";exit $rc}
    "Launch status: $((Get-ScheduledTask -TaskName $task).State); logs: $dir";exit 0
}
if($Mode -eq 'Start'){
    # This acknowledges training + H600 + production selection + Test1000 +
    # submission delivery + all R34 GPU work complete; training exit alone is insufficient.
    if(!$GpuAuthorized -or !$R34EntireProductionCompleted -or $Attempt){throw 'Start requires BOTH -GpuAuthorized and -R34EntireProductionCompleted'}
    if(!(Test-Path $FusionPython) -or !(Test-Path 'r38_r39_evaluate.py')){throw 'Shared evaluator and separate fusion interpreter required'}
    $receipt=Get-Content $ready -Raw | ConvertFrom-Json
    if($receipt.passed -ne $true -or $receipt.cuda_initialized -ne $false){throw 'Real CPU Prepare required'}
    $null=New-Item -ItemType Directory -Path "$root/attempts" -Force
    $lock=[IO.File]::Open("$root/start.lock",'OpenOrCreate','ReadWrite','None')
    try {
        if((Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue).State -in @('Running','Queued') -or @(Active-Tasks).Count){throw 'Another MMD workload is active; no task queued'}
        if(Test-Path "$root/pipeline-complete.json"){throw 'R38 pipeline already completed'}
        if((Test-Path "$root/train") -and !$Resume){throw 'Existing training state requires -Resume'}
        if($Resume -and !(Test-Path "$root/train/last.pth")){throw 'Resume requires committed last.pth'}
        $Attempt='attempt-{0}-{1}' -f [datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'),([guid]::NewGuid().ToString('N').Substring(0,8))
        $dir="$root/attempts/$Attempt";$null=New-Item -ItemType Directory -Path $dir
        $baseline=if($BaselineSpec){(Resolve-Path -LiteralPath $BaselineSpec).Path}else{(Resolve-Path 'mmd_r38_r39_v16.json').Path}
        Record "$dir/request.json" @{attempt=$Attempt;gpu_authorized=$true;r34_entire_production_completed=$true;resume=[bool]$Resume;
            ready_sha256=Sha $ready;fusion_python=(Resolve-Path $FusionPython).Path;baseline_spec=$baseline;
            baseline_sha256=Sha $baseline;evaluator_sha256=Sha 'r38_r39_evaluate.py';credit_sha256=Sha 'r38_r39_credit.py'}
        [IO.File]::WriteAllText("$pointer.tmp",$Attempt);[IO.File]::Move("$pointer.tmp",$pointer,$true)
        try {
            $argv=@('-NoProfile','-NonInteractive','-WindowStyle','Hidden','-File',$PSCommandPath,'-Mode','Run','-Attempt',$Attempt)
            $line=($argv | ForEach-Object {ConvertTo-R5AWindowsArgument ([string]$_)}) -join ' '
            $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument $line -WorkingDirectory $PSScriptRoot
            $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
            # Safety cap includes epoch-boundary grace and final export/CPU scoring.
            $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::FromHours(54)) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
            Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
            Start-ScheduledTask -TaskName $task
        } catch {Record "$dir/exit_code.txt" 80;throw}
        "Launch status: started $task; logs: $dir/{smoke,fit,export,score}/{stdout,stderr}.log; exit: $dir/exit_code.txt"
    } finally {$lock.Dispose()}
    exit 0
}
if(!$Attempt){throw 'Run requires a Start-created attempt'}
$dir="$root/attempts/$Attempt";$req=Get-Content "$dir/request.json" -Raw | ConvertFrom-Json
if($req.attempt -cne $Attempt -or !$req.gpu_authorized -or !$req.r34_entire_production_completed){throw 'Invalid request'}
$null=New-Item -ItemType File -Path "$dir/run.started"
$mutex=$null;$lock=$null;$owned=$false;$awake=$false;$code=80
try {
    $lock=[IO.File]::Open("$root/run.lock",'OpenOrCreate','ReadWrite','None')
    if((Sha $ready) -cne $req.ready_sha256 -or (Sha 'r38_r39_evaluate.py') -cne $req.evaluator_sha256 -or (Sha 'r38_r39_credit.py') -cne $req.credit_sha256){throw 'Admission/evaluator changed after Start'}
    if($req.baseline_spec -and (Sha $req.baseline_spec) -cne $req.baseline_sha256){throw 'Baseline changed after Start'}
    # Verify the frozen 19-stream baseline/OOF-head/witness assets before spending CUDA time.
    Environment;$env:CUDA_VISIBLE_DEVICES='-1'
    $sd="$dir/scoring-check";$null=New-Item -ItemType Directory -Path $sd
    $argv=@('r38_r39_evaluate.py','--check','--output',"$root/evaluation-checks/$Attempt")
    if($req.baseline_spec){$argv+=@('--baseline-spec',$req.baseline_spec)}
    $r=Invoke-R5AChildProcess -PythonPath $req.fusion_python -PythonArgs $argv -WorkingDirectory $PSScriptRoot `
        -StdoutPath "$sd/stdout.log" -StderrPath "$sd/stderr.log" -DeadlineUtc ([DateTimeOffset]::UtcNow.AddMinutes(30).ToUnixTimeSeconds()) -PollSeconds 10
    Record "$sd/process.json" $r
    $rc=if(!$r.CleanupOk -or $r.ActiveProcessesAfterCleanup -ne 0){81}elseif($r.TimedOut){75}else{[int]$r.Code}
    Record "$sd/exit_code.txt" $rc
    if($rc -ne 0){$code=$rc;throw 'Scoring assets unavailable; training not launched'}
    $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
    try {$owned=$mutex.WaitOne(0)} catch [Threading.AbandonedMutexException] {$owned=$true}
    if(!$owned){throw 'GPU mutex busy'}
    . "$PSScriptRoot/r18_windows_gpu.ps1"
    Add-Type -Name Power -Namespace MmdR38 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if(![MmdR38.Power]::SetThreadExecutionState([uint32]2147483649)){throw 'Temporary SYSTEM_REQUIRED failed'};$awake=$true
    Environment
    $steps=@('smoke','epoch1','epoch2','fit','export','score')
    foreach($stage in $steps){
        if($stage -eq 'smoke' -and $req.resume -and (Test-Path "$root/smoke.json")){continue}
        if($stage -eq 'fit' -and (Test-Path "$root/train/complete.json")){continue}
        if($stage -in @('epoch1','epoch2') -and $req.resume){continue}
        if(Test-Path "$dir/stop.requested"){$code=75;throw 'Pause requested'}
        $sd="$dir/$stage";$null=New-Item -ItemType Directory -Path $sd
        if($stage -ne 'score'){
            $busy=@(Active-Tasks);$python=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -OperationTimeoutSec 10 | ForEach-Object ProcessId)
            $gpu=@(Get-R18BlockingGpuProcesses)
            Record "$sd/admission.json" @{tasks=$busy;python=$python;blocking_gpu=$gpu}
            if($busy.Count -or $python.Count -or $gpu.Count){throw 'GPU not exclusive'}
            $env:CUDA_VISIBLE_DEVICES='0';$py=$deim
            if($stage -eq 'export'){$argv=@('r38_export.py','--attempt',$Attempt)}else{
                if($stage -eq 'epoch1'){$argv=@('r38_train.py','fit','--attempt',$Attempt,'--stop-after','1')}
                elseif($stage -eq 'epoch2'){$argv=@('r38_train.py','fit','--attempt',$Attempt,'--stop-after','2','--resume')}
                else {$argv=@('r38_train.py',$stage,'--attempt',$Attempt)}
                if($stage -eq 'fit'){$argv+='--resume'}
            }
        } else {
            # Release CUDA ownership once native export is durable. CPU scoring is immediate.
            $mutex.ReleaseMutex();$owned=$false
            if((Sha 'r38_r39_evaluate.py') -cne $req.evaluator_sha256 -or (Sha 'r38_r39_credit.py') -cne $req.credit_sha256 -or (Sha $req.baseline_spec) -cne $req.baseline_sha256){throw 'Scoring implementation/baseline changed during training'}
            $env:CUDA_VISIBLE_DEVICES='-1';$py=$req.fusion_python
            $argv=@('r38_r39_evaluate.py','--candidates',"$root/endpoint",'--output',"$root/evaluations/$Attempt")
            if($req.baseline_spec){$argv+=@('--baseline-spec',$req.baseline_spec)}
        }
        $hours=if($stage -eq 'fit'){52}elseif($stage -eq 'smoke'){2}else{3}
        $telemetry={param($process)
            $row=@{utc=[datetime]::UtcNow.ToString('o');pid=$process.Id;working_set_bytes=$process.WorkingSet64;
                gpu=@(Invoke-R5ANvidiaQuery '--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,clocks.gr')}
            Add-Content -LiteralPath "$sd/telemetry.jsonl" -Value (ConvertTo-Json $row -Compress)
        }
        $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs $argv -WorkingDirectory $PSScriptRoot `
            -StdoutPath "$sd/stdout.log" -StderrPath "$sd/stderr.log" -DeadlineUtc ([DateTimeOffset]::UtcNow.AddHours($hours).ToUnixTimeSeconds()) -PollSeconds 10 -OnPoll $telemetry
        Record "$sd/process.json" $r
        $rc=if(!$r.CleanupOk -or $r.ActiveProcessesAfterCleanup -ne 0){81}elseif($r.TimedOut){75}else{[int]$r.Code}
        Record "$sd/exit_code.txt" $rc
        if($rc -ne 0){$code=$rc;throw "Stage $stage failed"}
        if($stage -eq 'fit' -and !(Test-Path "$root/train/complete.json")){throw 'Fit missing Final100'}
        if($stage -eq 'export' -and !(Test-Path "$root/endpoint/report.json")){throw 'Export missing report'}
        if($stage -eq 'score' -and !(Test-Path "$root/evaluations/$Attempt/report.json")){throw 'Score missing report'}
    }
    Record "$root/pipeline-complete.json" @{attempt=$Attempt;request_sha256=Sha "$dir/request.json";export_report_sha256=Sha "$root/endpoint/report.json";score_report_sha256=Sha "$root/evaluations/$Attempt/report.json"}
    $code=0
} catch {($_ | Out-String) | Set-Content -LiteralPath "$dir/launcher_failure.txt"} finally {
    if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}
    if($awake){[void][MmdR38.Power]::SetThreadExecutionState([uint32]2147483648)}
    if($lock){$lock.Dispose()};Record "$dir/exit_code.txt" $code
}
exit $code
