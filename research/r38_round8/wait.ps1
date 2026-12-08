param([Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9-]+$')][string]$Attempt)
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$logs=Join-Path $root "runs/research/mmd-r38-round8/$Attempt/logs"
$exitFile=Join-Path $logs 'exit_code.txt'
$watch=[IO.FileSystemWatcher]::new($logs,'exit_code.txt')
$watch.EnableRaisingEvents=$true
try {
    while (!(Test-Path $exitFile)) {
        $event=$watch.WaitForChanged([IO.WatcherChangeTypes]::All,60000)
        if ($event.TimedOut -and !(Test-Path $exitFile) -and (Get-ScheduledTask -TaskName "MMD-R38-Round8-$Attempt").State -notin @('Running','Queued')) {
            throw "Task ended without exit record; logs: $logs"
        }
    }
} finally {$watch.Dispose()}
$code=[int](Get-Content $exitFile -Raw)
"Workload exit code: $code; logs: $logs"
exit $code
