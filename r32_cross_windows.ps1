#Requires -Version 7.0
# Scheduled, non-overwriting attempts; all attempts share the identity-bound export cache.
param([Parameter(Mandatory)][ValidateSet('Start','Run','Wait','Status')][string]$Mode,
      [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_-]{1,40}$')][string]$Attempt,
      [string]$Plan,[ValidatePattern('^[a-f0-9]{64}$')][string]$Sha256,
      [ValidateRange(5,360)][int]$Minutes=120,[switch]$AuthorizeProduction,[switch]$CheckLauncher)
$ErrorActionPreference='Stop'; Set-Location $PSScriptRoot
$base='runs/ops/r32-cross'; $dir="$base/attempts/$Attempt"; $task="MMD-R32-Cross-$Attempt"
$authPath="$dir/authorization.json"; $planPath="$dir/plan.json"; $signal="Global\$task"
function Hash($path){(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()}
function Record($path,$obj){ConvertTo-Json -InputObject $obj -Depth 10 | Set-Content -LiteralPath "$path.tmp" -Encoding utf8; Move-Item -LiteralPath "$path.tmp" -Destination $path -Force}
if ($Mode -in @('Wait','Status')) {
    $a=Get-Content $authPath -Raw | ConvertFrom-Json
    if($Mode -eq 'Wait') {
        $evt=[Threading.EventWaitHandle]::new($false,[Threading.EventResetMode]::ManualReset,$signal)
        try{if(!(Test-Path "$dir/exit_code.txt")){
            $until=[Math]::Max(1,[long]$a.deadline+180-[datetimeoffset]::UtcNow.ToUnixTimeSeconds())
            if(!$evt.WaitOne([TimeSpan]::FromSeconds($until))){throw "Deadline expired: inspect $dir/failure.txt, stage logs and scheduled task"}
        }}finally{$evt.Dispose()}
    }
    if(Test-Path "$dir/exit_code.txt"){$c=[int](Get-Content "$dir/exit_code.txt" -Raw); Write-Output "Exit: $c; logs: $dir/*/{stdout,stderr}.log"; exit $c}
    Write-Output "State: $((Get-ScheduledTask -TaskName $task).State); logs: $dir/*/{stdout,stderr}.log"; exit 0
}
if($Mode -eq 'Start') {
    if($CheckLauncher){
        if($Plan -or $Sha256 -or $AuthorizeProduction){throw 'Launcher check does not accept a production plan'}
        $Plan="$base/launcher-check.json"; $null=New-Item -ItemType Directory -Force $base
        Record $Plan @{schema='mmd-r32-cross-job-v1';code=@{'r32_cross_job.py'=(Hash 'r32_cross_job.py')};inputs=@{};stages=@(@{id='help';python='C:/Users/96451/.conda/envs/fusion/python.exe';gpu=$false;argv=@('r32_cross_job.py','--help')})}
        $Sha256=Hash $Plan
    }elseif(!$AuthorizeProduction -or !$Sha256 -or !$Plan -or (Hash $Plan) -cne $Sha256){throw 'Expected authorized production plan and independent SHA256'}
    if((Test-Path $dir) -or (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue)){throw 'Attempt already exists; choose a fresh ID to resume'}
    $null=New-Item -ItemType Directory $dir; Copy-Item -LiteralPath $Plan -Destination $planPath
    if((Hash $planPath) -cne $Sha256){throw 'Snapshot failed'}
    Record $authPath @{authorized=[bool]$AuthorizeProduction;launcher_check=[bool]$CheckLauncher;plan=$Sha256;launcher=(Hash $PSCommandPath);deadline=[datetimeoffset]::UtcNow.AddMinutes($Minutes).ToUnixTimeSeconds()}
    $argsLine='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -Attempt {1}' -f $PSCommandPath,$Attempt
    $act=New-ScheduledTaskAction -Execute (Get-Process -Id $PID).Path -Argument $argsLine -WorkingDirectory $PSScriptRoot
    $pr=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $set=New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::FromMinutes($Minutes+2)) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $task -Action $act -Principal $pr -Settings $set | Out-Null; Start-ScheduledTask -TaskName $task
    Write-Output "Started: $task; logs: $dir/*/{stdout,stderr}.log; final: $dir/exit_code.txt"; exit 0
}
$code=80; $mutex=$null; $owned=$false; $lock=$null; $awake=$false
$evt=[Threading.EventWaitHandle]::new($false,[Threading.EventResetMode]::ManualReset,$signal)
try {
    if(Test-Path "$dir/run.started"){throw 'Attempt cannot be rerun'}; $null=New-Item -ItemType File "$dir/run.started"
    $lock=[IO.File]::Open((Join-Path $PSScriptRoot "$base/production.lock"),'OpenOrCreate','ReadWrite','None')
    $a=Get-Content $authPath -Raw | ConvertFrom-Json
    if((!$a.authorized -and !$a.launcher_check) -or (Hash $planPath) -cne $a.plan -or (Hash $PSCommandPath) -cne $a.launcher){throw 'Plan/launcher/authorization mismatch'}
    $p=Get-Content $planPath -Raw | ConvertFrom-Json -AsHashtable
    if($p.schema -cne 'mmd-r32-cross-job-v1' -or !$p.stages.Count -or !$p.code.Count){throw 'Not a frozen Cross job'}
    if($a.launcher_check -and ($p.stages.Count -ne 1 -or ($p.stages[0].argv -join ' ') -cne 'r32_cross_job.py --help' -or $p.stages[0].gpu)){throw 'Launcher check is CPU / CLI help only'}
    foreach($k in $p.code.Keys){if((Hash $k) -cne $p.code[$k]){throw "Changed production dependency: $k"}}
    foreach($k in $p.inputs.Keys){if((Hash $k) -cne $p.inputs[$k]){throw "Changed production input: $k"}}
    . "$PSScriptRoot/r5a_windows_process.ps1"; . "$PSScriptRoot/r18_windows_gpu.ps1"
    Add-Type -Name Power -Namespace MmdCross -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if(![MmdCross.Power]::SetThreadExecutionState([uint32]2147483649)){throw 'Sleep hold failed'}; $awake=$true
    $env:MMD_CROSS_AUTH_PLAN_SHA=$a.plan;$env:PYTHONPATH=$PSScriptRoot;$env:PYTHONUTF8='1';$env:OMP_NUM_THREADS='2';$env:OPENBLAS_NUM_THREADS='2';$env:MKL_NUM_THREADS='2';$env:NUMEXPR_NUM_THREADS='2';$env:NUMBA_NUM_THREADS='2'
    $allowed=@('r32_route2_export.py','r32_cross_fusion.py','r32_cross_package.py','r32_cross_job.py')
    foreach($s in $p.stages){
        if($s.id -notmatch '^[a-zA-Z0-9_-]+$' -or $s.argv[0] -notin $allowed -or !$p.code.Contains($s.argv[0])){throw 'Unexpected stage'}
        if($s.gpu -and !$owned){
            $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU');try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
            if(!$owned){throw 'GPU mutex busy'}
            $tasks=@(Get-ScheduledTask | Where-Object {$_.TaskName -match '^MMD-' -and $_.TaskName -ne $task -and $_.State -in @('Running','Queued')} | ForEach-Object TaskName)
            $pids=@(Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^python(w)?\.exe$'} | ForEach-Object ProcessId)
            $gpuIds=@(Get-R18BlockingGpuProcesses)
            if(!$tasks.Count -and !$gpuIds.Count -and $pids.Count){
                # One bounded grace period for a short-lived CPU process. Recheck ALL gates;
                # never kill, exempt or start on top of a still-active workload.
                Record "$dir/initial-python.json" @{python=$pids;gpu=$gpuIds;tasks=$tasks}
                foreach($id in $pids){Wait-Process -Id $id -Timeout 10 -ErrorAction SilentlyContinue}
                $tasks=@(Get-ScheduledTask | Where-Object {$_.TaskName -match '^MMD-' -and $_.TaskName -ne $task -and $_.State -in @('Running','Queued')} | ForEach-Object TaskName)
                $pids=@(Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^python(w)?\.exe$'} | ForEach-Object ProcessId)
                $gpuIds=@(Get-R18BlockingGpuProcesses)
            }
            if($tasks.Count -or $pids.Count -or $gpuIds.Count){
                Record "$dir/competing.json" @{tasks=$tasks;python=$pids;gpu=$gpuIds;processes=@(Get-CimInstance Win32_Process | Where-Object {$_.ProcessId -in ($pids+$gpuIds)} | Select-Object ProcessId,ParentProcessId,Name,ExecutablePath)}
                throw 'Competing workload; no takeover (see competing.json)'
            }
        }
        if(!$s.gpu -and $owned){$mutex.ReleaseMutex();$owned=$false;$mutex.Dispose();$mutex=$null}
        if([datetimeoffset]::UtcNow.ToUnixTimeSeconds() -ge $a.deadline){$code=124;throw 'Deadline expired'}
        $env:CUDA_VISIBLE_DEVICES=if($s.gpu){'0'}else{'-1'}
        $sd="$dir/$($s.id)"; $null=New-Item -ItemType Directory $sd
        $r=Invoke-R5AChildProcess -PythonPath $s.python -PythonArgs ([string[]]$s.argv) -WorkingDirectory $PSScriptRoot -StdoutPath "$sd/stdout.log" -StderrPath "$sd/stderr.log" -DeadlineUtc $a.deadline
        Record "$sd/process.json" $r; $c=if(!$r.CleanupOk){81}elseif($r.TimedOut){124}else{[int]$r.Code}
        Set-Content "$sd/exit_code.txt" $c; if($c -ne 0){$code=$c;throw "Stage $($s.id): exit $c"}
    }; $code=0
} catch {$_ | Out-String | Set-Content "$dir/failure.txt"} finally {
    if($owned){$mutex.ReleaseMutex()}; if($mutex){$mutex.Dispose()}; if($awake){[void][MmdCross.Power]::SetThreadExecutionState([uint32]2147483648)}; if($lock){$lock.Dispose()}
    Record "$dir/final.json" @{exit_code=$code;finished_utc=[datetime]::UtcNow.ToString('o')};Set-Content "$dir/exit_code.txt" $code;[void]$evt.Set();$evt.Dispose()
};exit $code
