param([Parameter(Mandatory=$true)][string]$Root)
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$stdout=Join-Path $Root 'stdout.log'
$stderr=Join-Path $Root 'stderr.log'
$trace='MmdUsbHotplug01'
$etl=Join-Path $Root 'usb.etl'
# Read-only hub events, circular 16 MiB file; no reset/control request.
& logman.exe create trace $trace -ow -o $etl -f bincirc -max 16 `
    -p 'Microsoft-Windows-USB-USBHUB3' 0xffffffffffffffff 5 -ets `
    1> (Join-Path $Root 'trace-start.stdout.log') 2> (Join-Path $Root 'trace-start.stderr.log')
$traceStarted=($LASTEXITCODE -eq 0)
try {
    $p=Start-Process -FilePath 'C:\anaconda3\python.exe' -ArgumentList @('-B',(Join-Path $Root 'windows_hotplug_watch.py'),'--out',(Join-Path $Root 'receipt')) `
        -NoNewWindow -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    Write-Output "launched pid=$($p.Id) stdout=$stdout stderr=$stderr usb_etw=$traceStarted"
    $p.WaitForExit()
    $p.Refresh()
    $code=$p.ExitCode
    if($null -eq $code){$code=0;if(-not(Test-Path (Join-Path $Root 'receipt\complete.json'))){$code=1}}
    $code | Set-Content -Encoding ASCII (Join-Path $Root 'exit_code.txt')
} finally {
    if($traceStarted){
        & logman.exe stop $trace -ets 1> (Join-Path $Root 'trace-stop.stdout.log') 2> (Join-Path $Root 'trace-stop.stderr.log')
    }
}
Write-Output "final_exit_code=$code stdout=$stdout stderr=$stderr"
exit $code
