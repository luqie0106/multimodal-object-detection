#Requires -Version 7.0
param(
    [Parameter(Mandatory)][ValidateSet('Install','SetToken','Collect','Run','Start','Stop','Status','Uninstall')][string]$Mode,
    [string]$ProjectDir,
    [ValidateSet('none','mmd')][string]$Adapter = 'none'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$homeDir = Join-Path $env:ProgramData 'TX-Monitor'
$taskName = 'TX-Monitor'
$endpoint = 'https://tx-monitor.luchenrui007.workers.dev'
. "$PSScriptRoot/collector.ps1"

function Write-Record([string]$Path, $Value) {
    [IO.File]::WriteAllText("$Path.tmp", (ConvertTo-Json -InputObject $Value -Depth 6 -Compress), [Text.UTF8Encoding]::new($false))
    [IO.File]::Move("$Path.tmp", $Path, $true)
}
function Write-Log([string]$Event) {
    $path = "$homeDir/monitor.log"
    if ([IO.File]::Exists($path) -and (Get-Item -LiteralPath $path).Length -ge 131072) {
        [IO.File]::Move($path, "$path.1", $true)
    }
    [IO.File]::AppendAllText($path, "$( [datetime]::UtcNow.ToString('o') ) $Event`n")
}
function Assert-Admin {
    if (![Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Run this command in an elevated PowerShell 7 terminal.' }
}
function Protect-Directory {
    $acl = [Security.AccessControl.DirectorySecurity]::new()
    $acl.SetAccessRuleProtection($true, $false)
    foreach ($sid in @('S-1-5-18', 'S-1-5-32-544')) {
        $rule = [Security.AccessControl.FileSystemAccessRule]::new(
            [Security.Principal.SecurityIdentifier]::new($sid), 'FullControl', 'ContainerInherit,ObjectInherit', 'None', 'Allow')
        $acl.AddAccessRule($rule)
    }
    Set-Acl -LiteralPath $homeDir -AclObject $acl
}

if ($Mode -eq 'Install') {
    Assert-Admin
    if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) { throw 'TX-Monitor already installed. Uninstall it before reinstalling.' }
    $null = New-Item -ItemType Directory -Path $homeDir -Force
    Protect-Directory
    foreach ($name in @('monitor.ps1', 'collector.ps1', 'mmd.ps1')) {
        Copy-Item -LiteralPath "$PSScriptRoot/$name" -Destination "$homeDir/$name" -Force
    }
    Write-Record "$homeDir/config.json" @{ project_dir = $ProjectDir; adapter = $Adapter }
    $action = New-ScheduledTaskAction -Execute (Join-Path $PSHOME 'pwsh.exe') -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -File `"$homeDir/monitor.ps1`" -Mode Run" -WorkingDirectory $homeDir
    $triggers = @((New-ScheduledTaskTrigger -AtStartup),
        (New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(5) -RepetitionInterval ([timespan]::FromMinutes(5))))
    $principal = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([timespan]::FromMinutes(2)) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $triggers -Principal $principal -Settings $settings -Description 'Read-only GPU/training snapshot; one HTTPS attempt per 5-minute slot.' | Out-Null
    Start-ScheduledTask -TaskName $taskName
    "Installed and started: $taskName; log: $homeDir/monitor.log; cycle exit: $homeDir/exit_code.txt"
    exit 0
}
if ($Mode -eq 'SetToken') {
    Assert-Admin
    if (![IO.File]::Exists("$homeDir/config.json")) { throw 'Install TX-Monitor first.' }
    # Machine DPAPI + SYSTEM/Administrators-only ACL permits boot without a user password/logon.
    $secret = Read-Host 'WRITE_TOKEN (hidden; stored only in Windows DPAPI)' -AsSecureString
    $pointer = [IntPtr]::Zero; $bytes = $null
    try {
        if (!$secret.Length) { throw 'Empty token rejected.' }
        $pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secret)
        $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer)
        if ($plain -notmatch '^[\x21-\x7e]{1,4096}$') { throw 'Expected a printable ASCII token without whitespace.' }
        $bytes = [Text.Encoding]::UTF8.GetBytes($plain)
        $encrypted = [Security.Cryptography.ProtectedData]::Protect($bytes, $null, [Security.Cryptography.DataProtectionScope]::LocalMachine)
        [IO.File]::WriteAllBytes("$homeDir/write-token.dpapi.tmp", $encrypted)
        [IO.File]::Move("$homeDir/write-token.dpapi.tmp", "$homeDir/write-token.dpapi", $true)
    } finally {
        if ($bytes) { [Array]::Clear($bytes, 0, $bytes.Length) }
        if ($pointer -ne [IntPtr]::Zero) { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer) }
        $plain = $null; $secret.Dispose()
    }
    Enable-ScheduledTask -TaskName $taskName | Out-Null
    Start-ScheduledTask -TaskName $taskName
    'WRITE_TOKEN saved. Monitor started; check Status for the HTTPS result (at most one attempt per five-minute slot).'
    exit 0
}
if ($Mode -eq 'Start') {
    Enable-ScheduledTask -TaskName $taskName | Out-Null
    Start-ScheduledTask -TaskName $taskName
    "Started: $taskName; log: $homeDir/monitor.log"; exit 0
}
if ($Mode -in @('Stop', 'Uninstall')) {
    Assert-Admin
    Disable-ScheduledTask -TaskName $taskName | Out-Null
    Stop-ScheduledTask -TaskName $taskName
    if ($Mode -eq 'Uninstall') {
        Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
        Remove-Item -LiteralPath $homeDir -Recurse -Force
    }
    "$Mode completed: $taskName"; exit 0
}
if ($Mode -eq 'Status') {
    $task = Get-ScheduledTask -TaskName $taskName
    $info = Get-ScheduledTaskInfo -TaskName $taskName
    [ordered]@{ task = $taskName; state = [string]$task.State; principal = $task.Principal.UserId;
        last_task_result = $info.LastTaskResult; next_run = $info.NextRunTime;
        token_present = [IO.File]::Exists("$homeDir/write-token.dpapi");
        last_cycle = (Read-TxJson "$homeDir/cycle.json"); sample = (Read-TxJson "$homeDir/sample.json") } | ConvertTo-Json -Depth 6
    exit 0
}
if ($Mode -eq 'Collect') {
    $config = Read-TxJson "$homeDir/config.json"
    if ($PSBoundParameters.ContainsKey('ProjectDir')) { $config = @{ project_dir = $ProjectDir; adapter = $Adapter } }
    ConvertTo-TxPayload (Get-TxSample $config $null).fields
    exit 0
}

# Short-lived scheduled process, not a resident Python service. All locks/files belong to this monitor.
$lock = $null; $code = 1
try {
    try { $lock = [IO.File]::Open("$homeDir/instance.lock", 'OpenOrCreate', 'ReadWrite', 'None') }
    catch [IO.IOException] { exit 0 }
    $config = Read-TxJson "$homeDir/config.json"
    $sample = Get-TxSample $config (Read-TxJson "$homeDir/source.json")
    [IO.File]::WriteAllText("$homeDir/sample.json", (ConvertTo-TxPayload $sample.fields))
    # Only the eight documented public fields leave Windows. Richer diagnostics stay local;
    # this guarantees no disclosure even without access to the deployed Worker source.
    $json = ConvertTo-TxPayload $sample.fields -PublicOnly
    if ($sample.source) { Write-Record "$homeDir/source.json" $sample.source }
    $cycle = @{ at = [datetime]::UtcNow.ToString('o'); status = $sample.fields.status; bytes = [Text.Encoding]::UTF8.GetByteCount($json) }
    $now = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $slot = [long][Math]::Floor($now / 300.0)
    $previous = Read-TxJson "$homeDir/last-attempt.json"
    if ($previous -and ($previous.slot -ge $slot -or ($previous.unix -and $now - $previous.unix -lt 295))) { $cycle.result = 'rate_limited'; $code = 0 }
    elseif (![IO.File]::Exists("$homeDir/write-token.dpapi")) { $cycle.result = 'token_missing'; $code = 2 }
    else {
        $bytes = $null; $client = $null; $request = $null; $response = $null; $handler = $null
        try {
            $bytes = [Security.Cryptography.ProtectedData]::Unprotect([IO.File]::ReadAllBytes("$homeDir/write-token.dpapi"), $null, [Security.Cryptography.DataProtectionScope]::LocalMachine)
            $token = [Text.Encoding]::UTF8.GetString($bytes)
            $handler = [Net.Http.HttpClientHandler]::new()
            $handler.AllowAutoRedirect = $false
            if ($config.http_proxy) {
                $handler.Proxy = [Net.WebProxy]::new([string]$config.http_proxy)
                $handler.UseProxy = $true
            }
            $client = [Net.Http.HttpClient]::new($handler)
            $client.Timeout = [timespan]::FromSeconds(20)
            $request = [Net.Http.HttpRequestMessage]::new([Net.Http.HttpMethod]::Post, "$endpoint/status")
            $request.Headers.Authorization = [Net.Http.Headers.AuthenticationHeaderValue]::new('Bearer', $token)
            $request.Content = [Net.Http.StringContent]::new($json, [Text.Encoding]::UTF8, 'application/json')
            # Persist before sending, including failures: restarts cannot retry the same slot.
            Write-Record "$homeDir/last-attempt.json" @{ slot = $slot; unix = $now }
            $response = $client.SendAsync($request, [Net.Http.HttpCompletionOption]::ResponseHeadersRead).GetAwaiter().GetResult()
            $cycle.http_status = [int]$response.StatusCode
            if ($response.IsSuccessStatusCode) { $cycle.result = 'uploaded'; $code = 0 }
            else { $cycle.result = 'http_failed'; $code = 3 }
        } catch { $cycle.result = 'upload_failed'; $code = 3 }
        finally {
            if ($bytes) { [Array]::Clear($bytes, 0, $bytes.Length) }
            $token = $null
            if ($response) { $response.Dispose() }; if ($request) { $request.Dispose() }
            if ($client) { $client.Dispose() }; if ($handler) { $handler.Dispose() }
        }
    }
    Write-Record "$homeDir/cycle.json" $cycle
    Write-Log "$($cycle.result) status=$($cycle.status) http=$($cycle.http_status) bytes=$($cycle.bytes)"
} catch {
    # Never log exception text: HTTP exceptions can contain headers or response content.
    Write-Log 'cycle_failed'
} finally {
    if ($lock) { [IO.File]::WriteAllText("$homeDir/exit_code.txt", [string]$code); $lock.Dispose() }
}
exit $code
