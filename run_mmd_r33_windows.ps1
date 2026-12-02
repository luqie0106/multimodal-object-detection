#Requires -Version 7.0
# One fixed R33 run. Start starts a fresh logging attempt; only the trainer owns partial outputs.
param(
    [Parameter(Mandatory)][ValidateSet('Start','Wait','Status','Run')][string]$Mode,
    [switch]$GpuAuthorized,
    [ValidatePattern('^attempt-\d{8}T\d{9}Z-[0-9a-f]{8}$')][string]$Attempt
)
$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'
Set-Location -LiteralPath $PSScriptRoot
$base='runs/ops/r33-best93'; $root=Join-Path $PSScriptRoot $base
$pointer="$root/current_attempt.txt"; $receipts="$root/completed"
$stages=@('live','fit','collect','score')
$deim=Join-Path $PSScriptRoot '.r11-envs/deim/Scripts/python.exe'
$fusion='C:/Users/96451/.conda/envs/fusion/python.exe' # r32_astra_job.ps1 study environment
$candidates="$base/endpoint/candidates.json.gz"; $evaluation="$base/evaluation"
$taskPrefix='MMD-R33-Best93-'

function Write-AtomicText($path, [string]$value) {
    [IO.File]::WriteAllText("$path.tmp", $value + "`n")
    [IO.File]::Move("$path.tmp", $path, $true)
}
function Record($path,$value) { Write-AtomicText $path (ConvertTo-Json -InputObject $value -Depth 10) }
function Read-Record($path) { Get-Content -LiteralPath $path -Raw | ConvertFrom-Json -AsHashtable }
function Digest($path) { (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant() }
function Assert-SameMap($actual,$saved,$label) {
    if($saved -isnot [Collections.IDictionary] -or $actual.Count -ne $saved.Count){throw "$label differs"}
    foreach($k in $actual.Keys){if($saved[$k] -cne $actual[$k]){throw "$label differs: $k"}}
}

if($Mode -in @('Wait','Status') -and !$Attempt){$Attempt=(Get-Content -LiteralPath $pointer -Raw).Trim()}
if($Mode -eq 'Start'){
    if(!$GpuAuthorized -or $Attempt){throw 'Start requires -GpuAuthorized and generates its own attempt ID'}
    $Attempt='attempt-{0}-{1}' -f [datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'),([guid]::NewGuid().ToString('N').Substring(0,8))
}
if($Attempt -notmatch '^attempt-\d{8}T\d{9}Z-[0-9a-f]{8}$'){throw 'Missing or invalid R33 attempt'}
$dir="$root/attempts/$Attempt"; $task="$taskPrefix$Attempt"; $exitFile="$dir/exit_code.txt"
$logs="$dir/<stage>/stdout.log, $dir/<stage>/stderr.log"

if($Mode -in @('Wait','Status')){
    if(!(Test-Path -LiteralPath "$dir/request.json")){throw "Unknown R33 attempt: $Attempt"}
    if($Mode -eq 'Wait'){
        $watch=[IO.FileSystemWatcher]::new($dir,'exit_code.txt'); $watch.EnableRaisingEvents=$true
        try {
            while(!(Test-Path -LiteralPath $exitFile)){
                $change=$watch.WaitForChanged([IO.WatcherChangeTypes]::All,60000)
                if($change.TimedOut -and (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue).State -notin @('Queued','Running') -and !(Test-Path -LiteralPath $exitFile)){
                    throw "Attempt stopped without a workload exit code; logs: $logs"
                }
            }
        } finally {$watch.Dispose()}
    }
    if(Test-Path -LiteralPath $exitFile){$c=[int](Get-Content -LiteralPath $exitFile -Raw); "Workload exit code: $c; logs: $logs"; exit $c}
    $state=(Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue).State
    $stage=if(Test-Path -LiteralPath "$dir/current_stage.txt"){(Get-Content -LiteralPath "$dir/current_stage.txt" -Raw).Trim()}else{'launch'}
    "Launch status: $state; stage: $stage; logs: $logs"; exit 0
}

function Get-Contract {
    $files=@('mmd_r33_best93.json','r33_deimv2.py','r33_score.py','run_mmd_r33_windows.ps1','r5a_windows_process.ps1','r18_windows_gpu.ps1')
    $hashes=@{}; foreach($f in $files){$hashes[$f]=Digest (Join-Path $PSScriptRoot $f)}; return $hashes
}
if($Mode -eq 'Start'){
    $null=New-Item -ItemType Directory -Path "$root/attempts" -Force
    $launchLock=[IO.File]::Open("$root/start.lock",'OpenOrCreate','ReadWrite','None')
    try {
        if(@(Get-ScheduledTask | Where-Object {$_.TaskName -like "$taskPrefix*" -and $_.State -in @('Running','Queued')}).Count){throw 'R33 attempt already active'}
        $contract=Get-Contract
        foreach($py in @($deim,$fusion)){if(!(Test-Path -LiteralPath $py -PathType Leaf)){throw "Missing interpreter: $py"}}
        $null=New-Item -ItemType Directory -Path $dir
        Record "$dir/request.json" @{attempt=$Attempt;run='r33-best93';gpu_authorized=$true;contract=$contract}
        Write-AtomicText $pointer $Attempt
        try {
            $line='-NoProfile -NonInteractive -WindowStyle Hidden -File "{0}" -Mode Run -Attempt {1}' -f $PSCommandPath,$Attempt
            $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument $line -WorkingDirectory $PSScriptRoot
            $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
            $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
            Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null
            Start-ScheduledTask -TaskName $task
        } catch {
            Write-AtomicText "$dir/launcher_failure.txt" ($_ | Out-String); Write-AtomicText $exitFile '80'; throw
        }
        "Launch status: started $task; logs: $logs; exit: $exitFile"
    } finally {$launchLock.Dispose()}
    exit 0
}

function Get-OutputHashes([string]$stage){
    $hashes=@{}
    $files=switch($stage){
        live    {'live.json'}
        fit     {'train/complete.json'; 'train/last.pth'}
        collect {'endpoint/report.json'; 'endpoint/candidates.json.gz'}
        score   {'evaluation/report.json'; 'evaluation/single_raw.json.gz'; 'evaluation/single_nms70.json.gz'; 'evaluation/R33.json.gz'}
    }
    foreach($f in $files){
        $path=Join-Path $root $f
        if(!(Test-Path -LiteralPath $path -PathType Leaf)){throw "Missing $stage output: $f"}
        if(!(Get-Item -LiteralPath $path).Length){throw "Empty $stage output: $f"}
        $hashes[$f]=Digest $path
    }
    if($stage -in @('fit','collect')){
        $isFit=$stage -eq 'fit'
        $report=if($isFit){Read-Record "$root/train/complete.json"}else{Read-Record "$root/endpoint/report.json"}
        $ckHash=if($isFit){$hashes['train/last.pth']}else{$fitCheckpoint}
        $expected=[IO.Path]::GetFullPath("$root/train/last.pth")
        if(!$report.checkpoint_path -or [IO.Path]::GetFullPath($report.checkpoint_path,$PSScriptRoot) -ine $expected -or
            $report.checkpoint_sha256 -cne $ckHash){throw "$stage report checkpoint does not match train/last.pth"}
        if(!$isFit -and $report.candidate_sha256 -cne $hashes['endpoint/candidates.json.gz']){throw 'Export report candidate SHA differs'}
    } elseif($stage -eq 'score'){
        $report=Read-Record "$root/evaluation/report.json"
        if($report.exit_code -ne 0 -or $report.input_report_sha256 -cne $collectReport){throw 'Evaluation report does not identify this export'}
        foreach($name in @('single_raw','single_nms70','R33')){
            if($report.results[$name].prediction_sha256 -cne $hashes["evaluation/$name.json.gz"]){throw "Scored prediction SHA differs: $name"}
        }
    }
    return $hashes
}
function Assert-GpuIdle($log){
    # Check before spawning our Python (Windows venv shims can have a resident parent).
    $tasks=@(Get-ScheduledTask | Where-Object {$_.TaskName -like 'MMD*' -and $_.TaskName -ne $task -and $_.State -in @('Running','Queued')} | ForEach-Object {$_.TaskName})
    $python=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -OperationTimeoutSec 10 | ForEach-Object {$_.ProcessId})
    $gpu=@(Get-R18BlockingGpuProcesses)
    Record "$log/admission.json" @{tasks=$tasks;python=$python;blocking_gpu=$gpu}
    if($tasks.Count -or $python.Count -or $gpu.Count){throw 'GPU busy; see admission.json'}
}

# The on-demand task may be clicked again: do not overwrite its original result.
$null=New-Item -ItemType File -Path "$dir/run.started"
$code=80; $runLock=$null; $mutex=$null; $owned=$false; $awake=$false
try {
    $runLock=[IO.File]::Open("$root/run.lock",'OpenOrCreate','ReadWrite','None')
    $req=Read-Record "$dir/request.json"; $contract=Get-Contract
    if($req.attempt -cne $Attempt -or $req.run -cne 'r33-best93' -or $req.gpu_authorized -ne $true){throw 'Invalid request'}
    Assert-SameMap $contract $req.contract 'Start/Run identity'
    . "$PSScriptRoot/r5a_windows_process.ps1"; . "$PSScriptRoot/r18_windows_gpu.ps1"
    Add-Type -Name Power -Namespace MmdR33 -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if(![MmdR33.Power]::SetThreadExecutionState([uint32]2147483649)){throw 'Temporary system power hold failed'}; $awake=$true
    $env:PYTHONUTF8='1'; $env:PYTHONPATH=$PSScriptRoot
    foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')){[Environment]::SetEnvironmentVariable($n,'2','Process')}
    $null=New-Item -ItemType Directory -Path $receipts -Force
    # A later receipt without its predecessor is inconsistent; never rerun into this state.
    $gap=$false; foreach($s in $stages){if(!(Test-Path -LiteralPath "$receipts/$s.json")){$gap=$true}elseif($gap){throw "Missing predecessor receipt for $s"}}
    $previous='r33-best93:v1'; $fitCheckpoint=$null; $collectReport=$null
    foreach($s in $stages){
        $sd="$dir/$s"; $null=New-Item -ItemType Directory -Path $sd
        Write-AtomicText "$dir/current_stage.txt" $s
        $marker="$receipts/$s.json"; $stageCode=80
        try {
            $gpuStage=$s -ne 'score'
            $py=if($gpuStage){$deim}else{$fusion}
            $argv=if($gpuStage){@('r33_deimv2.py',$s)}else{@('r33_score.py','--candidates',$candidates,'--output',$evaluation)}
            # The preceding receipt digest links score -> collect -> fit -> live. A scorer-only
            # change before the first successful score does not invalidate GPU receipts.
            $identity=@{run='r33-best93';stage=$s;predecessor=$previous;config=$contract['mmd_r33_best93.json'];script=$contract[$argv[0]];python=$py;argv=($argv -join ' ')}
            if((Digest $argv[0]) -cne $identity.script -or (Digest 'mmd_r33_best93.json') -cne $identity.config){throw 'Stage code/config changed after Start'}
            if(Test-Path -LiteralPath $marker){
                $saved=Read-Record $marker
                Assert-SameMap $identity $saved.identity "$s identity"
                $outputs=Get-OutputHashes $s
                Assert-SameMap $outputs $saved.outputs "$s completed outputs"
                Record "$sd/skipped.json" @{completed_attempt=$saved.attempt;receipt=$marker}
            } else {
                if($gpuStage){
                    if(!$owned){
                        $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU')
                        try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
                        if(!$owned){throw 'Shared MMD GPU mutex busy'}
                    }
                    Assert-GpuIdle $sd; $env:CUDA_VISIBLE_DEVICES='0'
                } else {
                    if($owned){$mutex.ReleaseMutex(); $owned=$false}; $env:CUDA_VISIBLE_DEVICES='-1'
                }
                $result=Invoke-R5AChildProcess -PythonPath $py -PythonArgs ([string[]]$argv) -WorkingDirectory $PSScriptRoot -StdoutPath "$sd/stdout.log" -StderrPath "$sd/stderr.log" -PollSeconds 60
                Record "$sd/process.json" $result
                if(!$result.CleanupOk){$stageCode=81; throw 'Stage process-tree cleanup failed'}
                if($result.Code -ne 0){$stageCode=[int]$result.Code; throw "Stage $s exited $stageCode"}
                $outputs=Get-OutputHashes $s
                Record $marker @{attempt=$Attempt;identity=$identity;outputs=$outputs}
            }
            if($s -eq 'fit'){$fitCheckpoint=$outputs['train/last.pth']}
            if($s -eq 'collect'){$collectReport=$outputs['endpoint/report.json']}
            $previous=Digest $marker; $stageCode=0
        } catch {$code=$stageCode; throw} finally {Write-AtomicText "$sd/exit_code.txt" $stageCode}
    }
    $code=0
} catch {Write-AtomicText "$dir/launcher_failure.txt" ($_ | Out-String)} finally {
    if($owned){$mutex.ReleaseMutex()}; if($mutex){$mutex.Dispose()}
    if($awake){[void][MmdR33.Power]::SetThreadExecutionState([uint32]2147483648)}
    Write-AtomicText $exitFile $code; if($runLock){$runLock.Dispose()}
}
exit $code
