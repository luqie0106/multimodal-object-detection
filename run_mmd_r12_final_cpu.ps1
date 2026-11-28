#Requires -Version 7.0
param([string]$AuditId=(Get-Date -Format yyyyMMdd-HHmmss))
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$py='.r12-envs/rfdetr/Scripts/python.exe'
$audit="runs/val/r12-final-cpu-$AuditId"
New-Item -ItemType Directory $audit -ErrorAction Stop | Out-Null
& $py r12_rf_lifecycle.py --output "$audit/lifecycle" 1> "$audit/lifecycle.stdout.log" 2> "$audit/lifecycle.stderr.log"
$code=$LASTEXITCODE;Set-Content "$audit/lifecycle.exit_code.txt" $code -Encoding ascii
if($code -ne 0){throw "CPU lifecycle failed; do not launch RF CUDA. Logs: $audit"}
& $py -m unittest tests.test_r12_rf_checkpoint tests.test_r12_rf tests.test_r12_rf_recover 1> "$audit/tests.stdout.log" 2> "$audit/tests.stderr.log"
$code=$LASTEXITCODE;Set-Content "$audit/tests.exit_code.txt" $code -Encoding ascii
if($code -ne 0){throw "CPU regression failed: $audit"}
& pwsh -NoProfile -File tests/test_r12_final_queue.ps1 1> "$audit/queue.stdout.log" 2> "$audit/queue.stderr.log"
$code=$LASTEXITCODE;Set-Content "$audit/queue.exit_code.txt" $code -Encoding ascii
if($code -ne 0){throw "Queue regression failed: $audit"}
& pwsh -NoProfile -File tests/test_r12_rf_only.ps1 1> "$audit/launcher.stdout.log" 2> "$audit/launcher.stderr.log"
$code=$LASTEXITCODE;Set-Content "$audit/launcher.exit_code.txt" $code -Encoding ascii
if($code -ne 0){throw "Launcher regression failed: $audit"}
"R12 CPU lifecycle/regression passed. Logs: $audit"
Get-Content "$audit/lifecycle/lifecycle.json" -Raw
