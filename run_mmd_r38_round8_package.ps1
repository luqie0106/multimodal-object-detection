#Requires -Version 7.0
param([ValidateSet('Start','Run','Wait')][string]$Mode='Start',
      [ValidatePattern('^[a-z0-9-]+$')][string]$Attempt='package-final-02')
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue';Set-Location $PSScriptRoot
$dir="runs/ops/r38-round8-production/$Attempt";$task="MMD-R38-R8-$Attempt"
if($Mode -eq 'Start'){
    if(Test-Path $dir){throw 'Existing packaging attempt'}
    New-Item -ItemType Directory $dir|Out-Null
    $act=New-ScheduledTaskAction -Execute (Get-Command pwsh).Source -Argument "-NoProfile -NonInteractive -File `"$PSCommandPath`" -Mode Run -Attempt $Attempt" -WorkingDirectory $PSScriptRoot
    $pr=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $set=New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $task -Action $act -Principal $pr -Settings $set|Out-Null;Start-ScheduledTask $task
    "Launch status: packaging started; stdout=$dir/stdout.log; stderr=$dir/stderr.log; exit=$dir/exit_code.txt";exit 0
}
if($Mode -eq 'Wait'){
    $w=[IO.FileSystemWatcher]::new((Join-Path $PSScriptRoot $dir),'exit_code.txt');$w.EnableRaisingEvents=$true
    try{while(!(Test-Path "$dir/exit_code.txt")){$null=$w.WaitForChanged([IO.WatcherChangeTypes]::All,60000)}}finally{$w.Dispose()}
    $rc=[int](Get-Content "$dir/exit_code.txt" -Raw);"Workload exit code: $rc; logs: $dir";exit $rc
}
$code=1
try{
    $env:CUDA_VISIBLE_DEVICES='-1';$env:PYTHONUTF8='1';$env:PYTHONPATH=$PSScriptRoot;$env:PYTHONDONTWRITEBYTECODE='1'
    . "$PSScriptRoot/r5a_windows_process.ps1"
    $r=Invoke-R5AChildProcess -PythonPath 'C:/Users/96451/.conda/envs/fusion/python.exe' -PythonArgs @('r38_round8_finalize_packages.py') -WorkingDirectory $PSScriptRoot -StdoutPath "$dir/stdout.log" -StderrPath "$dir/stderr.log" -DeadlineUtc ([DateTimeOffset]::UtcNow.AddMinutes(25).ToUnixTimeSeconds())
    $r|ConvertTo-Json -Depth 8|Set-Content "$dir/process.json";$code=if(!$r.CleanupOk){81}elseif($r.TimedOut){75}else{[int]$r.Code}
}catch{($_|Out-String)|Set-Content "$dir/failure.txt"}finally{Set-Content "$dir/exit_code.txt" $code}
exit $code
