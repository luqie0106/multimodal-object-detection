#Requires -Version 7.0
# No credentials, no writes to the Worker. Can be run by a temporary SYSTEM task.
param([Parameter(Mandatory)][ValidateSet('Worker','Restrictions')][string]$Phase)
$ErrorActionPreference = 'Stop'
$dir = Join-Path $env:ProgramData 'TX-Monitor-Xray'
$handler = [Net.Http.HttpClientHandler]::new()
$handler.Proxy = [Net.WebProxy]::new('http://127.0.0.1:18797')
$handler.UseProxy = $true
$handler.AllowAutoRedirect = $false
$client = [Net.Http.HttpClient]::new($handler)
$client.Timeout = [timespan]::FromSeconds(20)
$result = [ordered]@{ at = [datetime]::UtcNow.ToString('o');
    system = [Security.Principal.WindowsIdentity]::GetCurrent().IsSystem; phase = $Phase; checks = @() }
try {
    if ($Phase -eq 'Worker') {
        $response = $client.GetAsync('https://tx-monitor.luchenrui007.workers.dev/status').GetAwaiter().GetResult()
        try { $result.http_status = [int]$response.StatusCode; $result.passed = $result.http_status -eq 401 }
        finally { $response.Dispose() }
    } else {
        foreach ($url in @('https://example.com/', 'https://sub.tx-monitor.luchenrui007.workers.dev/',
                'https://1.1.1.1/', 'http://tx-monitor.luchenrui007.workers.dev/')) {
            $blocked = $false
            try {
                $response = $client.GetAsync($url).GetAwaiter().GetResult()
                $response.Dispose()
            } catch { $blocked = $true }
            $result.checks += @{ target = $url; blocked = $blocked }
        }
        $config = Get-Content "$dir/config.json" -Raw | ConvertFrom-Json -AsHashtable
        $rules = $config.routing.rules
        $result.exact_allowlist = $config.inbounds.Count -eq 1 -and $config.inbounds[0].listen -eq '127.0.0.1' -and
            $config.inbounds[0].port -eq 18797 -and $config.inbounds[0].protocol -eq 'http' -and
            !$config.inbounds[0].sniffing.enabled -and $config.outbounds.Count -eq 2 -and
            $config.outbounds[0].protocol -eq 'blackhole' -and $config.routing.domainStrategy -eq 'AsIs' -and
            $rules.Count -eq 2 -and $rules[0].domain.Count -eq 1 -and
            $rules[0].domain[0] -ceq 'full:tx-monitor.luchenrui007.workers.dev' -and
            $rules[0].port -eq '443' -and $rules[0].network -eq 'tcp' -and
            $rules[0].outboundTag -eq 'monitor-vless' -and $rules[1].outboundTag -eq 'block'
        $result.passed = $result.exact_allowlist -and @($result.checks | Where-Object { !$_.blocked }).Count -eq 0
    }
} catch { $result.passed = $false; $result.error_type = $_.Exception.GetType().Name }
finally { $client.Dispose(); $handler.Dispose() }
$json = ConvertTo-Json -InputObject $result -Depth 4
[IO.File]::WriteAllText("$dir/network-$($Phase.ToLowerInvariant()).json", $json)
$json
if (!$result.passed) { exit 1 }
