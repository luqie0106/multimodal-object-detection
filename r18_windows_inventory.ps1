#Requires -Version 7.0
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$out='runs/ops/r18-preparation'
New-Item -ItemType Directory $out -Force | Out-Null
$launch=Get-Content 'runs/val/mmd-r15-jobs/job-20261129-003315/launch.json' -Raw | ConvertFrom-Json
$files=@('run_mmd_r15_windows.ps1','r15_artifacts.py','r15_verify_bundle.py','r5a_windows_process.ps1')
$hash=@{}
foreach($f in $files){$hash[$f]=(Get-FileHash $f -Algorithm SHA256).Hash.ToLower()}
$os=Get-CimInstance Win32_OperatingSystem
@{utc=[DateTime]::UtcNow.ToString('o');free_ram_gib=$os.FreePhysicalMemory/1MB;free_disk_gib=(Get-PSDrive C).Free/1GB;files=$hash;r15_launch=$launch;python_commands=@(Get-Command python,uv,git -ErrorAction SilentlyContinue | Select-Object Name,Source);tasks=@(Get-ScheduledTask | Where-Object TaskName -like 'MMD-R1*' | Select-Object TaskName,State);processes=@(Get-CimInstance Win32_Process | Where-Object {$_.Name -match 'python|pwsh'} | Select-Object ProcessId,ParentProcessId,Name,CommandLine)} | ConvertTo-Json -Depth 15 | Set-Content "$out/initial-inventory.json"
'R18 read-only inventory saved: runs/ops/r18-preparation/initial-inventory.json'
