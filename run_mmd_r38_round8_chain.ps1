#Requires -Version 7.0
param([ValidateSet('Start','Run','Wait')][string]$Mode='Start')
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
Set-Location $PSScriptRoot
$dir='runs/ops/r38-round8-production/chain-01';$task='MMD-R38-R8-Production-Chain'
if($Mode -eq 'Start'){
    if(Test-Path $dir){throw 'Chain already registered'}
    New-Item -ItemType Directory $dir | Out-Null
    $action=New-ScheduledTaskAction -Execute (Get-Command pwsh).Source -Argument "-NoProfile -NonInteractive -File `"$PSCommandPath`" -Mode Run" -WorkingDirectory $PSScriptRoot
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 5) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask $task
    "Launch status: independent Windows chain started; logs: $dir/*/{stdout,stderr}.log; exit: $dir/exit_code.txt";exit 0
}
if($Mode -eq 'Wait'){
    $watch=[IO.FileSystemWatcher]::new((Join-Path $PSScriptRoot $dir),'exit_code.txt');$watch.EnableRaisingEvents=$true
    try{while(!(Test-Path "$dir/exit_code.txt")){$null=$watch.WaitForChanged([IO.WatcherChangeTypes]::All,60000)}}finally{$watch.Dispose()}
    $rc=[int](Get-Content "$dir/exit_code.txt" -Raw);"Workload exit code: $rc; logs: $dir";exit $rc
}
$code=80;$awake=$false
try {
    Add-Type -Name Power -Namespace MmdR38Chain -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if(![MmdR38Chain.Power]::SetThreadExecutionState([uint32]2147483649)){throw 'Sleep hold failed'};$awake=$true
    $deadline=[datetime]::UtcNow.AddHours(4)
    # Only the already-authorized Final export may precede this CPU-only chain.
    $final='runs/ops/r38-round8-production/attempts/final-01/exit_code.txt'
    $ready='runs/ops/r38-round8-production/production-ready.json'
    while(!(Test-Path $final) -or !(Test-Path $ready)){
        if([datetime]::UtcNow -gt $deadline){throw 'Final/production readiness deadline expired'}
        Start-Sleep -Seconds 10
    }
    if([int](Get-Content $final -Raw) -ne 0){throw 'Final export failed; no automatic inference retry'}
    $req=Get-Content $ready -Raw | ConvertFrom-Json -AsHashtable
    if(!$req.authorized -or $req.freeze_sha256 -cne 'f97c1937166a7f2deca61a4cc5fac49ca5140af184a48a7106c471c02d2ef5e7'){throw 'Invalid ready binding'}
    foreach($n in $req.code.Keys){if((Get-FileHash $n -Algorithm SHA256).Hash.ToLowerInvariant() -cne $req.code[$n]){throw "Code changed: $n"}}
    Copy-Item $ready "$dir/request.json"
    $env:PYTHONUTF8='1';$env:PYTHONPATH=$PSScriptRoot;$env:PYTHONUNBUFFERED='1';$env:PYTHONDONTWRITEBYTECODE='1';$env:CUDA_VISIBLE_DEVICES='-1'
    foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')){[Environment]::SetEnvironmentVariable($n,'2','Process')}
    (Get-Process -Id $PID).PriorityClass='Normal'
    . "$PSScriptRoot/r5a_windows_process.ps1"
    foreach($script in @('r38_round8_inspect.py','r38_round8_produce.py')){
        $stage=[IO.Path]::GetFileNameWithoutExtension($script);$sd="$dir/$stage";New-Item -ItemType Directory $sd | Out-Null
        $r=Invoke-R5AChildProcess -PythonPath 'C:/Users/96451/.conda/envs/fusion/python.exe' -PythonArgs @($script,'--authorize-production') -WorkingDirectory $PSScriptRoot -StdoutPath "$sd/stdout.log" -StderrPath "$sd/stderr.log" -DeadlineUtc ([DateTimeOffset]::UtcNow.AddHours(3).ToUnixTimeSeconds())
        $r|ConvertTo-Json -Depth 8|Set-Content "$sd/process.json"
        $rc=if(!$r.CleanupOk){81}elseif($r.TimedOut){75}else{[int]$r.Code};Set-Content "$sd/exit_code.txt" $rc
        if($rc -ne 0){$code=$rc;throw "Stage failed: $script"}
    }
    & pwsh -NoProfile -NonInteractive -File "$PSScriptRoot/r38_round8_receipt.ps1" > "$dir/receipt.stdout.log" 2> "$dir/receipt.stderr.log"
    if($LASTEXITCODE -ne 0){throw 'Receipt failed'}
    $code=0
}catch{($_|Out-String)|Set-Content "$dir/failure.txt"}finally{
    if($awake){[void][MmdR38Chain.Power]::SetThreadExecutionState([uint32]2147483648)}
    Set-Content "$dir/exit_code.txt" $code
}
exit $code
