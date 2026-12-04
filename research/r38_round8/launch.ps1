param(
    [Parameter(Mandatory)][ValidateSet('increment','joint','prepare','derive','freeze_check')][string]$Stage,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9-]+$')][string]$Attempt,
    [switch]$Worker
)
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$base="runs/research/mmd-r38-round8/$Attempt"
$logs="$base/logs"
$task="MMD-R38-Round8-$Attempt"
if (-not $Worker) {
    if (Test-Path $base) { throw "Existing attempt $base" }
    if (!(Test-Path 'runs/ops/r38-c3/pipeline-complete.json')) { throw 'R38 pipeline incomplete' }
    $running=@(Get-ScheduledTask | Where-Object {$_.TaskName -like 'MMD*' -and $_.State -in @('Running','Queued')})
    $python=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'")
    if ($running.Count -or $python.Count) { throw 'Wait for all active training/evaluation workloads to finish' }
    New-Item -ItemType Directory -Path $logs | Out-Null
    @{utc=[datetime]::UtcNow.ToString('o');tasks=@($running);python=@($python);
      cpu=@(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors);
      memory=Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory;
      stage=$Stage;attempt=$Attempt;priority='Normal';process_workers=4;numeric_threads_per_worker=2} |
        ConvertTo-Json -Depth 8 | Set-Content "$base/launch.json"
    $cmd="-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Stage $Stage -Attempt $Attempt -Worker"
    $action=New-ScheduledTaskAction -Execute (Get-Command pwsh).Source -Argument $cmd -WorkingDirectory $root
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 2) -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask -TaskName $task
    "Launch status: started $task; stdout=$logs/stdout.log; stderr=$logs/stderr.log; exit=$logs/exit_code.txt"
    exit 0
}
$code=1
try {
    (Get-Process -Id $PID).PriorityClass='Normal'
    $env:CUDA_VISIBLE_DEVICES='-1';$env:PYTHONUNBUFFERED='1';$env:PYTHONUTF8='1';$env:PYTHONDONTWRITEBYTECODE='1'
    foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')) {[Environment]::SetEnvironmentVariable($n,'2','Process')}
    $p=Start-Process C:/Users/96451/.conda/envs/fusion/python.exe -ArgumentList @('-B',"research/r38_round8/$Stage.py",'--output',"$base/evidence") -NoNewWindow -PassThru -RedirectStandardOutput "$logs/stdout.log" -RedirectStandardError "$logs/stderr.log"
    $null=$p.Handle;$p.PriorityClass='Normal';$p.WaitForExit();$p.Refresh();$code=$p.ExitCode
    if($null -eq $code){throw 'Missing exit code'}
} catch { $_ | Out-File "$logs/launcher-error.log"; $code=1 }
finally { Set-Content "$logs/exit_code.txt" $code }
exit $code
