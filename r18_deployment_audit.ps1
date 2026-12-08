#Requires -Version 7.0
param([string]$Output='runs/ops/r18-preparation/deployment-verification.json')
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$out='runs/ops/r18-preparation'
$files=@('mmd_r18_cascade.json','r18_setup.py','r18_ops.py','r18_cascade.py','r18_score.py','r18_control.py','r18_handoff.py','r18_c2.py','r18_tests.py','run_mmd_r18_windows.ps1','run_mmd_r18_cpu_windows.ps1','r18_windows_inventory.ps1','r18_deployment_audit.ps1','tests/test_r18_handoff.py','tests/test_r18_score.py','tests/test_r18_c2.py','tests/test_r18_control.py','tests/test_r18_windows.ps1')
$files+=@('r18_windows_gpu.ps1','r18_schedule_check.py','tests/test_r18_schedule.py','r18_package_evidence.py','docs/MMD_R17_cross_review.md','docs/MMD_R18_training_plan.md')
$files+=@('r18_review_check.py','tests/test_r18_review_fixes.py','tests/test_r18_fallback_windows.ps1','docs/MMD_R18_review_fixes.md')
$hash=@{}
foreach($f in $files){$hash[$f]=(Get-FileHash $f -Algorithm SHA256).Hash.ToLower()}
$launch=Get-Content 'runs/val/mmd-r15-jobs/job-20261129-003315/launch.json' -Raw | ConvertFrom-Json
$upstream=@{}
foreach($p in $launch.source.PSObject.Properties){$actual=(Get-FileHash $p.Name -Algorithm SHA256).Hash.ToLower();$upstream[$p.Name]=@{expected=$p.Value.ToLower();actual=$actual;unchanged=($p.Value.ToLower() -eq $actual)}}
$status=Get-Content 'runs/val/mmd-r15-jobs/job-20261129-003315/status.json' -Raw | ConvertFrom-Json
$os=Get-CimInstance Win32_OperatingSystem
@{utc=[DateTime]::UtcNow.ToString('o');files=$hash;upstream=$upstream;r15_status=$status;r18_tasks=@(Get-ScheduledTask | Where-Object TaskName -like 'MMD-R18-*' | Select-Object TaskName,State);free_ram_gib=$os.FreePhysicalMemory/1MB;free_disk_gib=(Get-PSDrive C).Free/1GB} | ConvertTo-Json -Depth 12 | Set-Content $Output
"R18 deployment and R15 protection audit saved; $Output"
