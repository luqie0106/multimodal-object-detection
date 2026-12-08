#Requires -Version 7.0
param([ValidateSet('F2','RTDETR')][string]$JobType='F2', [string]$JobId, [int]$IntervalSeconds=5)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$root = if ($JobType -eq 'F2') {'runs/val/mmd-r7-f2'} else {'runs/val/mmd-r7-rtdetr-jobs'}
if (!$JobId) { $JobId=(Get-Content (Join-Path $root 'current-job.txt') -Raw).Trim() }
$job=Join-Path $root "job-$JobId"
while ($true) {
    Write-Host "`nJOB $JobType $JobId $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    $statusFile=Join-Path $job 'status.json'
    if (Test-Path $statusFile) { Get-Content $statusFile }
    $files=@(Get-ChildItem $job -File -Recurse)
    Write-Host 'ERR'
    $files | Where-Object Name -eq 'stderr.log' | Sort-Object LastWriteTime -Descending | Select-Object -First 2 | ForEach-Object {
        Write-Host $_.FullName
        Get-Content $_.FullName -Tail 30 | Where-Object {$_ -match 'Error|Exception|Traceback|failed|Zero area'} | Select-Object -Last 3
    }
    Write-Host 'LOG'
    $files | Where-Object Name -eq 'stdout.log' | Sort-Object LastWriteTime -Descending | Select-Object -First 1 | ForEach-Object {
        Write-Host $_.FullName
        Get-Content $_.FullName -Tail 6 | ForEach-Object { ($_ -replace '\x1b\[[0-9;]*[A-Za-z]', '') }
    }
    $status = if (Test-Path $statusFile) { Get-Content $statusFile -Raw | ConvertFrom-Json }
    if ($JobType -eq 'RTDETR' -and $status.state -eq 'rtdetr-training') {
        $csv = "runs/rgbdt/mmd-r7-rtdetr-$JobId-night/results.csv"
        Write-Host "CSV (last five completed epochs): $csv"
        if (Test-Path $csv) {
        Import-Csv $csv | Select-Object -Last 5 | ForEach-Object {
            $row=@{}; $_.PSObject.Properties | ForEach-Object {$row[$_.Name.Trim()]=$_.Value}
            [pscustomobject]@{Epoch=$row['epoch']; Seconds=$row['time'];
                BoxOrGIoU=($row['train/box_loss'] ?? $row['train/giou_loss']);
                Cls=$row['train/cls_loss']; DflOrL1=($row['train/dfl_loss'] ?? $row['train/l1_loss']);
                LR=$row['lr/pg0']; Updates=($row['bt/optimizer_updates'] ?? $row['rtdetr/updates'])}
        } | Format-Table -AutoSize
        }
    }
    Write-Host 'GPU'
    nvidia-smi --query-gpu=pstate,power.draw,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv
    $exitFile=Join-Path $job 'exit_code.txt'
    if (Test-Path $exitFile) { Write-Host "Final exit code: $((Get-Content $exitFile -Raw).Trim())"; break }
    Start-Sleep -Seconds $IntervalSeconds
}
