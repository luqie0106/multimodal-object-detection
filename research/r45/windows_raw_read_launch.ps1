param([Parameter(Mandatory=$true)][string]$Root)
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$stdout=Join-Path $Root 'stdout.log'
$stderr=Join-Path $Root 'stderr.log'
$record=(Get-WinEvent -LogName System -MaxEvents 1).RecordId
Write-Output "launch_status=starting stdout=$stdout stderr=$stderr"
$p=Start-Process -FilePath 'C:\anaconda3\python.exe' -ArgumentList @('-B',(Join-Path $Root 'windows_raw_read_probe.py'),'--out',(Join-Path $Root 'receipt')) `
    -NoNewWindow -PassThru -Wait -RedirectStandardOutput $stdout -RedirectStandardError $stderr
$code=$p.ExitCode
$code | Set-Content -Encoding ASCII (Join-Path $Root 'launcher.exit_code.txt')
$events=@(Get-WinEvent -LogName System -FilterXPath "*[System[EventRecordID > $record]]" -ErrorAction SilentlyContinue | Select-Object TimeCreated,RecordId,Id,LevelDisplayName,ProviderName,Message)
ConvertTo-Json -InputObject $events -Depth 5 | Set-Content -Encoding UTF8 (Join-Path $Root 'events.json')
Write-Output "final_exit_code=$code stdout=$stdout stderr=$stderr"
exit $code
