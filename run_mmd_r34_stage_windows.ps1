#Requires -Version 7.0
# Independent scheduled CPU admission / endpoint export / diagnostic score. No automatic GPU queue.
param([Parameter(Mandatory)][ValidateSet('Start','Run','Status','Wait')][string]$Mode,
      [ValidateSet('prepare','collect','score')][string]$Stage,
      [switch]$GpuAuthorized,
      [ValidatePattern('^attempt-\d{8}T\d{9}Z-[0-9a-f]{8}$')][string]$Attempt)
$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Set-Location $PSScriptRoot
$root=Join-Path $PSScriptRoot 'runs/ops/r34-x-full'; $code=80
function Record($p,$v){[IO.File]::WriteAllText("$p.tmp",(ConvertTo-Json -InputObject $v -Depth 20)+"`n");[IO.File]::Move("$p.tmp",$p,$true)}
function Hash($p){(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant()}
if($Mode -eq 'Start'){
    if(!$Stage -or $Attempt -or (($Stage -eq 'collect') -ne [bool]$GpuAuthorized)){throw 'Choose a stage; only collect requires -GpuAuthorized'}
    if($Stage -eq 'collect' -and @(Get-ScheduledTask | Where-Object {$_.TaskName -like 'MMD*' -and $_.State -in @('Running','Queued')}).Count){throw 'MMD task active; no GPU job queued'}
    $Attempt='attempt-{0}-{1}' -f [datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'),([guid]::NewGuid().ToString('N').Substring(0,8))
    $dir="$root/stages/$Attempt"; $null=New-Item -ItemType Directory -Path $dir -Force
    $files=@('r34_x_full.py','r34_export.py','r34_evaluate.py','run_mmd_r34_stage_windows.ps1','r5a_windows_process.ps1','r18_windows_gpu.ps1')
    $hashes=@{}; foreach($f in $files){$hashes[$f]=Hash $f}
    Record "$dir/request.json" @{stage=$Stage;attempt=$Attempt;gpu_authorized=[bool]$GpuAuthorized;code=$hashes}
    try{
        $line='-NoProfile -NonInteractive -WindowStyle Hidden -File "{0}" -Mode Run -Attempt {1}' -f $PSCommandPath,$Attempt
        $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument $line -WorkingDirectory $PSScriptRoot
        $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
        $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::FromHours(4)) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
        Register-ScheduledTask -TaskName "MMD-R34-Stage-$Attempt" -Action $action -Principal $principal -Settings $settings | Out-Null
        Start-ScheduledTask -TaskName "MMD-R34-Stage-$Attempt"
    }catch{Record "$dir/exit_code.txt" 80;throw}
    "Launch status: started $Attempt; logs: $dir/<step>/stdout.log, $dir/<step>/stderr.log; exit: $dir/exit_code.txt";exit 0
}
if(!$Attempt){throw 'Attempt required'}
$dir="$root/stages/$Attempt"; $exitFile="$dir/exit_code.txt"; $logs="$dir/<step>/stdout.log, $dir/<step>/stderr.log"
$req=Get-Content "$dir/request.json" -Raw | ConvertFrom-Json -AsHashtable
if($Mode -in @('Status','Wait')){
    if($Mode -eq 'Wait'){
        $watch=[IO.FileSystemWatcher]::new($dir,'exit_code.txt');$watch.EnableRaisingEvents=$true
        try{while(!(Test-Path $exitFile)){
            $event=$watch.WaitForChanged([IO.WatcherChangeTypes]::All,60000)
            if($event.TimedOut -and !(Test-Path $exitFile) -and (Get-ScheduledTask -TaskName "MMD-R34-Stage-$Attempt").State -notin @('Running','Queued')){throw "No durable exit record; logs: $logs"}
        }}finally{$watch.Dispose()}
    }
    if(Test-Path $exitFile){$rc=[int](Get-Content $exitFile -Raw);"Workload exit code: $rc; logs: $logs";exit $rc}
    "Launch status: $((Get-ScheduledTask -TaskName "MMD-R34-Stage-$Attempt").State); logs: $logs";exit 0
}
$lock=$null;$mutex=$null;$owned=$false;$awake=$false
try{
    $null=New-Item -ItemType File "$dir/run.started"
    $lock=[IO.File]::Open("$root/run.lock",'OpenOrCreate','ReadWrite','None')
    foreach($f in $req.code.Keys){if((Hash $f) -cne $req.code[$f]){throw "Changed stage code: $f"}}
    Add-Type -Name Power -Namespace MmdR34Stage -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if(![MmdR34Stage.Power]::SetThreadExecutionState([uint32]2147483649)){throw 'Temporary sleep hold failed'};$awake=$true
    . "$PSScriptRoot/r5a_windows_process.ps1"
    $deim=Join-Path $PSScriptRoot '.r11-envs/deim/Scripts/python.exe';$fusion='C:/Users/96451/.conda/envs/fusion/python.exe'
    $env:PYTHONUTF8='1';$env:PYTHONPATH=$PSScriptRoot
    foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')){[Environment]::SetEnvironmentVariable($n,'1','Process')}
    $env:CUDA_VISIBLE_DEVICES='-1'
    switch($req.stage){
        prepare {$steps=@(@{id='prepare';python=$deim;argv=@('r34_x_full.py','prepare')},@{id='evaluation-check';python=$fusion;argv=@('r34_evaluate.py','--check')})}
        collect {
            if(!$req.gpu_authorized){throw 'Missing GPU authorization'}
            $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU');try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
            if(!$owned){throw 'GPU mutex busy'}
            . "$PSScriptRoot/r18_windows_gpu.ps1"
            $busy=@(Get-ScheduledTask | Where-Object {$_.TaskName -like 'MMD*' -and $_.TaskName -ne "MMD-R34-Stage-$Attempt" -and $_.State -in @('Running','Queued')})
            $python=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -OperationTimeoutSec 10)
            if($busy.Count -or $python.Count -or @(Get-R18BlockingGpuProcesses).Count){throw 'GPU occupied; no takeover'}
            $env:CUDA_VISIBLE_DEVICES='0';$steps=@(@{id='collect';python=$deim;argv=@('r34_export.py')})
        }
        score {$steps=@(@{id='score';python=$fusion;argv=@('r34_evaluate.py','--candidates','runs/ops/r34-x-full/endpoint','--output',"runs/ops/r34-x-full/evaluations/$Attempt")})}
        default {throw 'Unknown stage'}
    }
    foreach($s in $steps){
        $sd="$dir/$($s.id)";$null=New-Item -ItemType Directory $sd
        $r=Invoke-R5AChildProcess -PythonPath $s.python -PythonArgs ([string[]]$s.argv) -WorkingDirectory $PSScriptRoot -StdoutPath "$sd/stdout.log" -StderrPath "$sd/stderr.log" -DeadlineUtc ([DateTimeOffset]::UtcNow.AddHours(3).ToUnixTimeSeconds()) -PollSeconds 5
        Record "$sd/process.json" $r
        $code=if(!$r.CleanupOk){81}elseif($r.TimedOut){75}else{[int]$r.Code};Record "$sd/exit_code.txt" $code
        if($code -ne 0){throw "Stage $($s.id) failed"};$code=80
    };$code=0
}catch{($_|Out-String)|Set-Content "$dir/failure.txt"}finally{
    if($awake){[void][MmdR34Stage.Power]::SetThreadExecutionState([uint32]2147483648)}
    if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()};if($lock){$lock.Dispose()};Record $exitFile $code
}
exit $code
