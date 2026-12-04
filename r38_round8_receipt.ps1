# Read-only production receipt, including exact deployment bytes and task exits.
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
Set-Location $PSScriptRoot
$root='runs/ops/r38-round8-production'
$files=@()
$wanted=@('mmd_r38_round8_production.json','research/r38_round8/production_sources.json',
    'r38_round8_production_contracts.py','r38_round8_test_export.py','r38_round8_produce.py','r38_round8_inspect.py',
    'r38_round8_fusion.py','run_mmd_r38_round8_production.ps1')
$wanted+=@(Get-ChildItem "$root/receipts" -File -ErrorAction SilentlyContinue | ForEach-Object FullName)
$wanted+=@(Get-ChildItem "$root/attempts" -File -Recurse -ErrorAction SilentlyContinue | ForEach-Object FullName)
$wanted+=@(Get-ChildItem "$root/v24-v27" -File -Recurse -ErrorAction SilentlyContinue | ForEach-Object FullName)
foreach($d in @('C3-Test1000','Best1280-Test1000','Final1280-Test1000')) {
    foreach($n in @('report.json','index.json','candidates.json.gz')) {
        if(Test-Path "$root/cache/$d/$n"){$wanted+="$root/cache/$d/$n"}
    }
}
foreach($n in $wanted) {
    $p=Get-Item -LiteralPath $n
    $files+=@{path=$p.FullName;bytes=$p.Length;sha256=(Get-FileHash $p.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}
}
$r=@{utc=[datetime]::UtcNow.ToString('o');files=$files;
    tasks=@(Get-ScheduledTask | Where-Object {$_.TaskName -like 'MMD-R38-R8-Production-*'} | ForEach-Object {$i=Get-ScheduledTaskInfo $_;@{name=$_.TaskName;state=[string]$_.State;result=$i.LastTaskResult}});
    python=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" | Select-Object ProcessId,ParentProcessId,CommandLine);
    gpu=@(& nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader)}
$p="$root/final_receipt.json"
$r | ConvertTo-Json -Depth 12 | Set-Content $p -Encoding utf8
"Receipt saved: $p"
