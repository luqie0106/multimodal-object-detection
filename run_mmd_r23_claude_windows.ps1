#Requires -Version 7.0
# Claude-R23-only R15 CPU launcher: single process, 1 BLAS thread, BelowNormal, no CUDA, no GPU lock.
param(
 [Parameter(Mandatory)][ValidateSet('Start','Run','Status')][string]$Mode,
 [Parameter(Mandatory)][ValidatePattern('^[a-z0-9-]+$')][string]$Phase,
 [string]$Output='runs/val/mmd-r23-claude',
 [string]$ExtraArgs=''
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
if($Output -notmatch '^runs/val/mmd-r23-claude(?:[-/][a-zA-Z0-9_-]+)*$'){throw 'Claude-R23-only output required'}
$py=$Phase -replace '-.*$',''
$script=if($Phase -like 'noise*'){'r23_claude_noise.py'}elseif($Phase -like 'synth*'){'r23_claude_synth.py'}elseif($Phase -like 'probe*'){'r23_claude_probe.py'}elseif($Phase -like 'ext*'){'r23_claude_oracle_ext.py'}else{'r23_claude_oracle.py'}
$log="$Output/logs/$Phase"
$taskName='MMD-R23-Claude-CPU'
if($Mode -eq 'Status'){
 $state=(Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue).State
 "Launch status: $state; logs: $log/stdout.log, $log/stderr.log"
 if(Test-Path "$log/exit_code.txt"){"Workload exit code: $(Get-Content "$log/exit_code.txt")"}
 exit
}
if($Mode -eq 'Start'){
 $task=Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
 if($task -and $task.State -in @('Running','Queued')){throw 'R23 Claude CPU task is active'}
 if(Test-Path $log){throw 'Phase logs already exist; preserve them and use a fresh phase name'}
 New-Item -ItemType Directory $log -Force|Out-Null
 Copy-Item $script "$log/source.py"
 $engine=(Get-Process -Id $PID).Path
 $arguments='-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Mode Run -Phase {1} -Output {2} -ExtraArgs "{3}"' -f $PSCommandPath,$Phase,$Output,$ExtraArgs
 $action=New-ScheduledTaskAction -Execute $engine -Argument $arguments -WorkingDirectory $PSScriptRoot
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Force|Out-Null
 Start-ScheduledTask $taskName
 "Launched R23 Claude $Phase; logs: $log/stdout.log, $log/stderr.log; exit: $log/exit_code.txt"
 exit
}
. "$PSScriptRoot/r5a_windows_process.ps1"
$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1';$env:PYTHONUTF8='1';$env:PYTHONPATH=$PSScriptRoot
try{
 $pyArgs=@("$log/source.py",$py,'--output',$Output)
 if($ExtraArgs){$pyArgs+=($ExtraArgs -split ' ')}
 $r=Invoke-R5AChildProcess -PythonPath 'C:\Users\96451\.conda\envs\fusion\python.exe' `
  -PythonArgs $pyArgs -WorkingDirectory $PSScriptRoot `
  -StdoutPath "$log/stdout.log" -StderrPath "$log/stderr.log" -PollSeconds 10 `
  -OnPoll {param($p) $p.PriorityClass='BelowNormal';
    @{pid=$p.Id;working_set_bytes=$p.WorkingSet64;peak_working_set_bytes=$p.PeakWorkingSet64;
      threads=$p.Threads.Count;timestamp_utc=[DateTime]::UtcNow.ToString('o')}|
      ConvertTo-Json|Set-Content "$log/resources.json"}
 $r|ConvertTo-Json -Depth 6|Set-Content "$log/process.json"
 Set-Content "$log/exit_code.txt" $r.Code -Encoding ascii
}catch{
 $_|Out-String|Set-Content "$log/launcher_failure.txt"
 Set-Content "$log/exit_code.txt" 80 -Encoding ascii
}
