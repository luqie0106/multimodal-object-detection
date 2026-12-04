#Requires -Version 7.0
param([Parameter(Mandatory)][ValidateSet('Start','Run','Wait')][string]$Mode,
      [Parameter(Mandatory)][ValidatePattern('^[a-z0-9-]+$')][string]$Attempt,
      [ValidateSet('C3','Best','Final','produce','inspect')][string]$Stage,
      [switch]$AuthorizeProduction)
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
Set-Location $PSScriptRoot
$base="runs/ops/r38-round8-production/attempts/$Attempt";$task="MMD-R38-R8-Production-$Attempt"
function Save($p,$v){$v|ConvertTo-Json -Depth 16|Set-Content -LiteralPath $p -Encoding utf8}
if($Mode -eq 'Start') {
    if(!$AuthorizeProduction -or !$Stage -or (Test-Path $base)){throw 'Explicit authorized fresh production attempt required'}
    $busy=@(Get-ScheduledTask|Where-Object {$_.TaskName -like 'MMD*' -and $_.State -in @('Running','Queued')})
    if($busy.Count){throw 'Active workload; no takeover'}
    $null=New-Item -ItemType Directory $base
    $script=if($Stage -eq 'produce'){'r38_round8_produce.py'}elseif($Stage -eq 'inspect'){'r38_round8_inspect.py'}else{'r38_round8_test_export.py'}
    $argv=if($Stage -in @('produce','inspect')){@('--authorize-production')}else{@('--parent',$Stage,'--authorize-production')}
    $hash=@{}
    foreach($f in @($script,'r38_round8_production_contracts.py','r38_round8_fusion.py','mmd_r38_round8_production.json','research/r38_round8/production_sources.json')){
        $hash[$f]=(Get-FileHash $f -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    Save "$base/request.json" @{stage=$Stage;script=$script;argv=$argv;code=$hash;authorized=$true;
      authorization='User approved V24-V27 frozen production; all native exports on tianxuan; shared caches; sequential per-version validation/package; no automatic submission or C4';
      freeze_sha256='f97c1937166a7f2deca61a4cc5fac49ca5140af184a48a7106c471c02d2ef5e7';utc=[datetime]::UtcNow.ToString('o')}
    $action=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument "-NoProfile -NonInteractive -File `"$PSCommandPath`" -Mode Run -Attempt $Attempt" -WorkingDirectory $PSScriptRoot
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::FromHours(4)) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask $task
    "Launch status: started $task; stdout=$base/stdout.log; stderr=$base/stderr.log; exit=$base/exit_code.txt";exit 0
}
if($Mode -eq 'Wait') {
    $watch=[IO.FileSystemWatcher]::new((Join-Path $PSScriptRoot $base),'exit_code.txt');$watch.EnableRaisingEvents=$true
    try{while(!(Test-Path "$base/exit_code.txt")){
        $event=$watch.WaitForChanged([IO.WatcherChangeTypes]::All,60000)
        if($event.TimedOut -and (Get-ScheduledTask $task).State -notin @('Running','Queued') -and !(Test-Path "$base/exit_code.txt")){throw 'Task ended without exit record'}
    }}finally{$watch.Dispose()}
    $code=[int](Get-Content "$base/exit_code.txt" -Raw);"Workload exit code: $code; logs: $base/{stdout,stderr}.log";exit $code
}
$code=80;$mutex=$null;$owned=$false;$awake=$false
try {
    if(Test-Path "$base/run.started"){throw 'Existing attempt cannot rerun'}
    $null=New-Item -ItemType File "$base/run.started"
    $req=Get-Content "$base/request.json" -Raw|ConvertFrom-Json -AsHashtable
    if(!$req.authorized){throw 'Missing authorization'}
    foreach($f in $req.code.Keys){if((Get-FileHash $f -Algorithm SHA256).Hash.ToLowerInvariant() -cne $req.code[$f]){throw "Source changed: $f"}}
    Add-Type -Name Power -Namespace MmdR38Production -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if(![MmdR38Production.Power]::SetThreadExecutionState([uint32]2147483649)){throw 'Sleep hold failed'};$awake=$true
    (Get-Process -Id $PID).PriorityClass='Normal'
    $env:PYTHONUTF8='1';$env:PYTHONPATH=$PSScriptRoot;$env:PYTHONUNBUFFERED='1';$env:PYTHONDONTWRITEBYTECODE='1';$env:CUDA_VISIBLE_DEVICES='-1'
    foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')){[Environment]::SetEnvironmentVariable($n,'2','Process')}
    $py='C:/Users/96451/.conda/envs/fusion/python.exe'
    if($req.stage -in @('C3','Best','Final')) {
        $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU');try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
        if(!$owned){throw 'GPU mutex occupied'}
        . "$PSScriptRoot/r18_windows_gpu.ps1"
        $busy=@(Get-ScheduledTask|Where-Object {$_.TaskName -like 'MMD*' -and $_.TaskName -ne $task -and $_.State -in @('Running','Queued')})
        $python=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'")
        if($busy.Count -or $python.Count -or @(Get-R18BlockingGpuProcesses).Count){throw 'GPU occupied; no takeover'}
        $py=Join-Path $PSScriptRoot '.r11-envs/deim/Scripts/python.exe';$env:CUDA_VISIBLE_DEVICES='0'
    }
    . "$PSScriptRoot/r5a_windows_process.ps1"
    $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs ([string[]]@($req.script)+[string[]]$req.argv) -WorkingDirectory $PSScriptRoot -StdoutPath "$base/stdout.log" -StderrPath "$base/stderr.log" -DeadlineUtc ([DateTimeOffset]::UtcNow.AddHours(3).ToUnixTimeSeconds()) -PollSeconds 5
    Save "$base/process.json" $r
    $code=if(!$r.CleanupOk){81}elseif($r.TimedOut){75}else{[int]$r.Code}
}catch{($_|Out-String)|Set-Content "$base/failure.txt"}finally{
    if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}
    if($awake){[void][MmdR38Production.Power]::SetThreadExecutionState([uint32]2147483648)}
    Save "$base/exit_code.txt" $code
}
exit $code
