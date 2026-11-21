$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$repo = 'C:\Users\96451\projects\mmd'
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$entry = Join-Path $PSScriptRoot 'train_yolo_3modal.py'
$run = Split-Path -Parent $PSScriptRoot
$stdout = Join-Path $run 'stdout.log'
$stderr = Join-Path $run 'stderr.log'
$status = Join-Path $run 'task_status.json'
if ((Test-Path $stdout) -or (Test-Path $stderr) -or (Test-Path (Join-Path $run 'args.yaml'))) {
    throw "The training directory has already been used: $run"
}
$null = New-Item -Path $status -ItemType File
$record = [ordered]@{
    launcher_pid = $PID
    started_utc = [DateTimeOffset]::UtcNow.ToString('o')
    state = 'running'
}
$record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
$code = 1
$awake = $false
try {
    Add-Type @'
using System.Runtime.InteropServices;
public static class RgbdtTrainingPower {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
    $awake = [RgbdtTrainingPower]::SetThreadExecutionState([uint32]2147483649) -ne 0
    if (!$awake) { throw 'Windows rejected the task-local no-sleep request.' }

    Set-Location -LiteralPath $repo
    $env:PYTHONPATH = $repo
    $env:PYTHONIOENCODING = 'utf-8'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $command = ('/d /c "{0} run --no-capture-output -n fusion python -B -u {1} --fixed-100epoch-dir {2}"' -f $conda,$entry,$run)
    $child = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo -NoNewWindow `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $record['cmd_pid'] = $child.Id
    $record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
    $child.WaitForExit()
    $child.Refresh()
    $code = $child.ExitCode
    if ($code -eq 0) {
        foreach ($relative in ('args.yaml', 'results.csv', 'weights/best.pt', 'weights/last.pt')) {
            if ((Get-Item -LiteralPath (Join-Path $run $relative)).Length -le 0) {
                throw "Empty training output: $relative"
            }
        }
    }
} catch {
    $code = 1
    $_ | Out-String | Add-Content -LiteralPath $stderr -Encoding utf8
} finally {
    if ($awake) { $null = [RgbdtTrainingPower]::SetThreadExecutionState([uint32]2147483648) }
    $record['state'] = 'finished'
    $record['exit_code'] = $code
    $record['finished_utc'] = [DateTimeOffset]::UtcNow.ToString('o')
    $record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
}
exit $code
