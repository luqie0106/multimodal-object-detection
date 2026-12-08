$ErrorActionPreference='Stop'
Set-Location C:/Users/96451/projects/mmd
$base='runs/research/mmd-round8-box/lineage-02'
$receipt=[ordered]@{
    utc=[DateTime]::UtcNow.ToString('o')
    lineage_exit_code=(Get-Content "$base/logs/exit_code.txt" -Raw).Trim()
    derive_exit_code=(Get-Content 'runs/research/mmd-round8-box-derive/derived-02/logs/exit_code.txt' -Raw).Trim()
    artifacts=@(Get-ChildItem "$base/evidence" -File | ForEach-Object {[ordered]@{path=$_.FullName;sha256=(Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower();bytes=$_.Length}})
    sources=@(Get-ChildItem research/round8 -File | ForEach-Object {[ordered]@{path=$_.FullName;sha256=(Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower();bytes=$_.Length}})
    python_processes=@(Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^python'} | Select-Object ProcessId,ParentProcessId,CommandLine)
    tasks=@(Get-ScheduledTask -TaskName 'MMD-Round8-*' | Select-Object TaskName,State)
}
$receipt | ConvertTo-Json -Depth 8 | Set-Content "$base/final_receipt.json" -Encoding utf8
Write-Output "$base/final_receipt.json"
