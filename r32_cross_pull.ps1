#Requires -Version 7.0
# Run on the captain's Windows machine. Passwords are never script arguments.
param([Parameter(Mandatory)][ValidateSet('Client','Pull')][string]$Mode,
      [ValidatePattern('^[A-Za-z0-9_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9.-]*$')][string]$Peer,
      [ValidateRange(1,65535)][int]$Port=22,
      [ValidateSet('R6','R7','Source','Candidate')][string]$Asset,
      [ValidatePattern('^/[A-Za-z0-9_./+-]+$')][string]$RemotePath,
      [ValidatePattern('^[a-f0-9]{64}$')][string]$ExpectedSha256,[long]$ExpectedBytes)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
if ($Mode -eq 'Client') {
    $bin=Get-Command ssh.exe,scp.exe,sftp.exe
    $v=(& ssh.exe -V 2>&1 | Out-String).Trim()
    $s=(& sftp.exe -h 2>&1 | Out-String); $c=(& scp.exe 2>&1 | Out-String)
    try {$cap=[string](Get-WindowsCapability -Online -Name 'OpenSSH.Client*' -ErrorAction Stop).State} catch {$cap='Not queried (no elevation)'}
    if(!($s.Contains('usage: sftp') -and $c.Contains('usage: scp') -and $v.Contains('OpenSSH'))) { throw 'Client unavailable' }
    [ordered]@{machine=$env:COMPUTERNAME;utc=[datetime]::UtcNow.ToString('o');capability=$cap;ssh_version=$v;
      binaries=@($bin|Select-Object Name,Source,@{n='FileVersion';e={(Get-Item $_.Source).VersionInfo.FileVersion}});
      sftp_and_scp_usage_ok=$true;peer_contacted=$false} | ConvertTo-Json -Depth 4
    exit 0
}
if (!$Peer -or !$Asset) {throw 'Supply the authorized user@host, port and asset'}
if ($Asset -eq 'R6') {
    $RemotePath='/root/autodl-tmp/dfine_work/run_rgbir_s0/out/best_stg2.pth'; $ExpectedBytes=510575830
    $ExpectedSha256='48e2484819d3a431c47a401d34705f3e6ead46979191cfeb13491aae44738b39'
} elseif ($Asset -eq 'R7') {
    $RemotePath='/root/autodl-tmp/deimv2_work/runs/deimv2l_rgbir_fuse_1024/epoch100.pth'; $ExpectedBytes=526462158
    $ExpectedSha256='0bacecc1eac8cc2c72ac5b018192ba633d7e344b59dcbce8bb478a5725ff02a6'
}
if(!$RemotePath -or !$ExpectedSha256 -or $ExpectedBytes -le 0 -or $RemotePath.Split('/') -contains '..') {throw 'Bind one exact remote file, size and full digest first'}
$folder="runs/ops/r32-cross/assets/$Asset/$ExpectedSha256"; $null=New-Item -ItemType Directory -Force $folder
$dst=Join-Path $folder (Split-Path -Leaf $RemotePath); $part="$dst.partial"
function Verified($path){ (Test-Path -LiteralPath $path -PathType Leaf) -and (Get-Item -LiteralPath $path).Length -eq $ExpectedBytes -and (Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant() -ceq $ExpectedSha256 }
if(Test-Path -LiteralPath $dst){if(!(Verified $dst)){throw "Existing final file differs: $dst"}; Write-Output "Verified existing $dst";exit 0}
# Host key must already be trusted (verified on first interactive login). No agent forwarding.
$opts=@('-o','StrictHostKeyChecking=yes','-o','ForwardAgent=no','-o','ConnectTimeout=12','-o','NumberOfPasswordPrompts=1')
$meta=@(& ssh.exe @opts -p $Port $Peer "test -r '$RemotePath' && stat -c %s -- '$RemotePath' && sha256sum -- '$RemotePath'")
if($LASTEXITCODE -ne 0 -or $meta.Length -lt 2 -or $meta[-2] -cne [string]$ExpectedBytes -or ($meta[-1] -split '\s+')[0] -cne $ExpectedSha256){throw 'Remote read permission, size, or frozen SHA check failed'}
if(!(Verified $part)) {
    if ((Test-Path $part) -and (Get-Item $part).Length -ge $ExpectedBytes) {throw "Bad completed partial; quarantine $part before retry"}
    # -a resumes downloads; -b - fails on an unsuccessful get. First BatchMode option wins,
    # permitting the native OpenSSH terminal password prompt even with SFTP batch input.
    "get -a `"$RemotePath`" `"$($part.Replace('\','/'))`"" | & sftp.exe @opts -o BatchMode=no -P $Port -b - $Peer
    if ($LASTEXITCODE -ne 0) {throw "SFTP interrupted: rerun identical command to resume $part"}
}
if (!(Verified $part)) {throw "SHA/size mismatch; quarantine $part, do not use"}
Move-Item -LiteralPath $part -Destination $dst
[ordered]@{asset=$Asset;bytes=$ExpectedBytes;sha256=$ExpectedSha256;path=$dst;transport='Windows OpenSSH SFTP';utc=[datetime]::UtcNow.ToString('o')} | ConvertTo-Json | Tee-Object -FilePath "$dst.receipt.json"
