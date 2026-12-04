$ErrorActionPreference='Stop'
$root='C:/Users/96451/projects/mmd'
Set-Location $root
$base='runs/research/mmd-round8/fixed-03'
$py='C:/Users/96451/.conda/envs/fusion/python.exe'
$versions=& $py -B -c 'import importlib.metadata as m,json; print(json.dumps({k:m.version(k) for k in ("numpy","scikit-learn","joblib","ensemble-boxes","psutil","threadpoolctl")}))'
if($LASTEXITCODE -ne 0){throw 'Version read failed'}
$receipt=[ordered]@{
    utc=[DateTime]::UtcNow.ToString('o')
    main_exit_code=(Get-Content "$base/logs/exit_code.txt" -Raw).Trim()
    statistics_exit_code=(Get-Content 'runs/research/mmd-round8-stats/paired-01/logs/exit_code.txt' -Raw).Trim()
    versions=($versions | ConvertFrom-Json)
    sources=@(Get-ChildItem research/round8 -File | ForEach-Object { [ordered]@{path=$_.FullName;sha256=(Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower();bytes=$_.Length} })
    python_processes=@(Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^python'} | Select-Object ProcessId,ParentProcessId,CommandLine)
    scheduled_tasks=@(Get-ScheduledTask -TaskName 'MMD-Round8-*' | Select-Object TaskName,State)
    reports=@(Get-Item "$base/evidence/report.json",'runs/research/mmd-round8-stats/paired-01/evidence/report.json' | ForEach-Object {[ordered]@{path=$_.FullName;sha256=(Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower();bytes=$_.Length}})
}
$receipt | ConvertTo-Json -Depth 8 | Set-Content "$base/final_receipt.json" -Encoding utf8
Write-Output "$base/final_receipt.json"
