param([ValidatePattern('^[a-zA-Z0-9-]+$')][string]$Attempt='joint-01')
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$base="runs/research/mmd-r38-round8/$Attempt"
$artifacts=@()
foreach($stage in @('increment-01','prepare-01',$Attempt,'derive-01','freeze-01')) {
    $dir="runs/research/mmd-r38-round8/$stage"
    foreach($p in Get-ChildItem $dir -File -Recurse) {
        $artifacts+=@{path=$p.FullName;bytes=$p.Length;sha256=(Get-FileHash $p.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}
    }
}
$sidecars=@{}
$asset=Get-Content mmd_r29_production_assets.json -Raw | ConvertFrom-Json
foreach($name in @('f3_b2long_1024','f3_r0_1024','r1full_1280')) {
    $member=$asset.members | Where-Object id -eq $name
    $p=Join-Path $asset.source_roots.($member.root) "$name.json"
    $sidecars[$name]=Get-Content $p -Raw | ConvertFrom-Json
}
$sources=@()
foreach($p in @((Get-Item mmd_r38_round8_production.json),(Get-Item r38_round8_fusion.py)) + @(Get-ChildItem research/r38_round8 -File)) {
    $sources+=@{path=$p.FullName;bytes=$p.Length;sha256=(Get-FileHash $p.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}
}
$result=@{utc=[datetime]::UtcNow.ToString('o');artifacts=$artifacts;sidecars=$sidecars;sources=$sources;
    python=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" | Select-Object ProcessId,ParentProcessId,CommandLine);
    tasks=@(Get-ScheduledTask | Where-Object {$_.TaskName -like 'MMD-R38*'} | ForEach-Object {
        $i=Get-ScheduledTaskInfo $_;@{name=$_.TaskName;state=[string]$_.State;result=$i.LastTaskResult}})}
$result | ConvertTo-Json -Depth 24 | Set-Content "$base/production_freeze_receipt.json"
"Receipt saved: $base/production_freeze_receipt.json"
