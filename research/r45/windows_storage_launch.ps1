param(
    [Parameter(Mandatory=$true)][string]$Root,
    [Parameter(Mandatory=$true)][string]$DataName
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$started = Get-Date
function Save-SystemEvents([string]$Name) {
    $events = @(Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=$started.AddMinutes(-2)} -ErrorAction SilentlyContinue |
        Where-Object { $_.ProviderName -match 'disk|stor|ntfs|usb|whea|kernel-pnp' -or $_.Level -le 3 } |
        Select-Object TimeCreated,Id,LevelDisplayName,ProviderName,Message)
    ConvertTo-Json -InputObject $events -Depth 5 | Set-Content -Encoding UTF8 (Join-Path $Root $Name)
}
Save-SystemEvents 'events-before.json'
$report = Join-Path $Root 'receipt'
$stdout = Join-Path $Root 'stdout.log'
$stderr = Join-Path $Root 'stderr.log'
$arguments = @('-B', (Join-Path $Root 'windows_storage_probe.py'), '--manifest',
    (Join-Path $Root 'expected.json'), '--out', $report, '--data-name', $DataName)
Write-Output "launch_status=starting stdout=$stdout stderr=$stderr receipt=$report"
$process = Start-Process -FilePath 'C:\anaconda3\python.exe' -ArgumentList $arguments -NoNewWindow -PassThru -Wait `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr
$code = $process.ExitCode
$code | Set-Content -Encoding ASCII (Join-Path $Root 'launcher.exit_code.txt')
Save-SystemEvents 'events-after.json'
Get-Partition | Where-Object DriveLetter -in 'C','D','E','F','G' |
    Select-Object DiskNumber,PartitionNumber,DriveLetter,Size,Offset |
    ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $Root 'partitions-after.json')
Get-Volume -DriveLetter C,D | Select-Object DriveLetter,Size,SizeRemaining |
    ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $Root 'volumes-after.json')
Write-Output "final_exit_code=$code stdout=$stdout stderr=$stderr"
exit $code
