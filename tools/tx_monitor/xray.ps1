#Requires -Version 7.0
# Dedicated loopback egress; runtime and node credentials live outside the project.
param([Parameter(Mandatory)][ValidateSet('Install','Test','Start','Stop','Status','Uninstall')][string]$Mode)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$dir = Join-Path $env:ProgramData 'TX-Monitor-Xray'
$taskName = 'TX-Monitor-Xray'

if ($Mode -eq 'Status') {
    $task = Get-ScheduledTask -TaskName $taskName
    $info = Get-ScheduledTaskInfo -TaskName $taskName
    $listeners = @(Get-NetTCPConnection -State Listen -LocalPort 18797 -ErrorAction SilentlyContinue)
    [ordered]@{ task = $taskName; state = [string]$task.State; principal = $task.Principal.UserId;
        last_task_result = $info.LastTaskResult; listener_count = $listeners.Count;
        listeners = @($listeners | Select-Object LocalAddress, LocalPort, OwningProcess);
        release = (Get-Content "$dir/release.json" -Raw | ConvertFrom-Json) } | ConvertTo-Json -Depth 4
    exit 0
}
if (![Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Use an elevated PowerShell 7 terminal.' }

if ($Mode -in @('Install','Test')) {
    $release = Get-Content "$dir/release.json" -Raw | ConvertFrom-Json
    if ((Get-FileHash -LiteralPath "$dir/xray.exe" -Algorithm SHA256).Hash.ToLowerInvariant() -cne $release.exe_sha256) {
        throw 'Xray executable differs from verified release.'
    }
    $p = Start-Process -FilePath "$dir/xray.exe" -ArgumentList @('run','-test','-config',"$dir/config.json") -WorkingDirectory $dir `
        -RedirectStandardOutput "$dir/test.stdout.log" -RedirectStandardError "$dir/test.stderr.log" -WindowStyle Hidden -PassThru
    try {
        if (!$p.WaitForExit(20000)) { $p.Kill(); throw 'Xray configuration test timed out.' }
        if ($p.ExitCode -ne 0) { throw 'Xray configuration test failed; inspect local restricted test logs.' }
    } finally { $p.Dispose() }
    if ($Mode -eq 'Test') { 'Xray executable hash and configuration test passed.'; exit 0 }
    if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) { throw 'Xray task already installed.' }
    if (@(Get-NetTCPConnection -State Listen -LocalPort 18797 -ErrorAction SilentlyContinue).Count) { throw 'Port 18797 already in use.' }
    $action = New-ScheduledTaskAction -Execute "$dir/xray.exe" -Argument "run -config `"$dir/config.json`"" -WorkingDirectory $dir
    $principal = New-ScheduledTaskPrincipal -UserId SYSTEM -LogonType ServiceAccount -RunLevel Highest
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([timespan]::Zero) -MultipleInstances IgnoreNew `
        -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
        -RestartCount 3 -RestartInterval ([timespan]::FromMinutes(5))
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings `
        -Trigger (New-ScheduledTaskTrigger -AtStartup) -Description 'Dedicated loopback HTTP proxy; only TX monitor Worker TCP 443 is allowed.' | Out-Null
    Start-ScheduledTask -TaskName $taskName
    'Installed and started TX-Monitor-Xray; endpoint: http://127.0.0.1:18797'; exit 0
}
if ($Mode -eq 'Start') {
    Enable-ScheduledTask -TaskName $taskName | Out-Null
    Start-ScheduledTask -TaskName $taskName
    'Started TX-Monitor-Xray'; exit 0
}
Disable-ScheduledTask -TaskName $taskName | Out-Null
$owned = @(Get-Process -Name xray -ErrorAction SilentlyContinue | Where-Object {
    $_.Path -eq [IO.Path]::GetFullPath("$dir/xray.exe")
})
Stop-ScheduledTask -TaskName $taskName
foreach ($p in $owned) {
    try { if (!$p.WaitForExit(10000)) { throw 'Proxy process has not stopped; runtime files retained.' } }
    finally { $p.Dispose() }
}
if ($Mode -eq 'Uninstall') {
    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
    Remove-Item -LiteralPath $dir -Recurse -Force
}
"$Mode completed: TX-Monitor-Xray"
