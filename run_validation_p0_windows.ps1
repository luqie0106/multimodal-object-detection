param(
    [Parameter(Mandatory)] [string] $RunDir
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$repo = 'C:\Users\96451\projects\mmd'
$conda = 'C:\anaconda3\Library\bin\conda.bat'
$entry = Join-Path $PSScriptRoot 'validate_rgbdt_p0.py'
$stdout = Join-Path $RunDir 'stdout.log'
$stderr = Join-Path $RunDir 'stderr.log'
$status = Join-Path $RunDir 'task_status.json'
if ((Test-Path $status) -or (Test-Path $stdout) -or (Test-Path $stderr)) {
    throw "This validation directory has already been used: $RunDir"
}
$started = [DateTimeOffset]::UtcNow.ToString('o')
$record = [ordered]@{ launcher_pid = $PID; started_utc = $started; state = 'running' }
$record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
$code = 1
try {
    Set-Location -LiteralPath $repo
    $env:PYTHONPATH = $repo
    $env:PYTHONIOENCODING = 'utf-8'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $command = ('/d /c "{0} run --no-capture-output -n fusion python -B -u {1} {2}"' -f $conda, $entry, $RunDir)
    $child = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WorkingDirectory $repo -NoNewWindow `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $record['cmd_pid'] = $child.Id
    $record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
    $child.WaitForExit()
    $code = $child.ExitCode
} catch {
    $_ | Out-String | Add-Content -LiteralPath $stderr -Encoding utf8
} finally {
    $record['state'] = 'finished'
    $record['exit_code'] = $code
    $record['finished_utc'] = [DateTimeOffset]::UtcNow.ToString('o')
    $record | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding utf8
}
exit $code
