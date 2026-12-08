#Requires -Version 7.0
# Copies completed R33 states only; never controls or opens the trainer process.
param([Parameter(Mandatory)][ValidateSet('Start','Run','Status')][string]$Mode)
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue';Set-Location $PSScriptRoot
$root=Join-Path $PSScriptRoot 'runs/ops/r33-best93';$out="$root/archive-observed";$task='R33-Preserve-FirstWindow'
function Record($p,$v){[IO.File]::WriteAllText("$p.tmp",(ConvertTo-Json -InputObject $v -Depth 10)+"`n");[IO.File]::Move("$p.tmp",$p,$true)}
if($Mode -eq 'Status'){
    if(Test-Path "$out/preserve-exit.txt"){"Workload exit code: $([int](Get-Content "$out/preserve-exit.txt" -Raw)); logs: $out/stdout.log, $out/stderr.log"}
    else{"Launch status: $((Get-ScheduledTask -TaskName $task).State); logs: $out/stdout.log, $out/stderr.log"};exit 0
}
if($Mode -eq 'Start'){
    $null=New-Item -ItemType Directory -Path $out -Force
    if(Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue){throw 'Preservation task already registered'}
    $cmd='/d /s /c ""{0}" -NoProfile -NonInteractive -File "{1}" -Mode Run 1>"{2}" 2>"{3}""' -f (Get-Process -Id $PID).Path,$PSCommandPath,"$out/stdout.log","$out/stderr.log"
    $action=New-ScheduledTaskAction -Execute $env:ComSpec -Argument $cmd -WorkingDirectory $PSScriptRoot
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::FromHours(4)) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null;Start-ScheduledTask -TaskName $task
    "Launch status: started $task; logs: $out/stdout.log, $out/stderr.log; exit: $out/preserve-exit.txt";exit 0
}
$code=80
try{
    $until=[datetime]::UtcNow.AddHours(3)
    do{
        $source=Get-Item "$root/train/last.pth";$telemetry=Get-ChildItem "$root/train/epoch-*.json"|Sort-Object Name|Select-Object -Last 1
        # Training writes telemetry first, then atomically replaces last.pth. Only copy after that commit.
        if($telemetry -and $source.LastWriteTimeUtc -gt $telemetry.LastWriteTimeUtc){
            $name="observed-$($source.LastWriteTimeUtc.Ticks).pth";$dest="$out/$name"
            if(!(Test-Path $dest)){
                $r=$null;$w=$null
                try{
                    # Share Delete permits the trainer's os.replace while we retain the old file handle.
                    $r=[IO.File]::Open($source.FullName,'Open','Read',([IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete))
                    $w=[IO.File]::Open("$dest.partial",'CreateNew','Write','None');$r.CopyTo($w)
                }finally{if($w){$w.Dispose()};if($r){$r.Dispose()}}
                [IO.File]::Move("$dest.partial",$dest)
                $after=Get-Item "$root/train/last.pth"
                Record "$dest.json" @{snapshot=$dest;observed_epoch=($telemetry.BaseName);source_bytes=$source.Length;source_mtime_utc=$source.LastWriteTimeUtc.ToString('o');source_unchanged_during_copy=($after.LastWriteTimeUtc -eq $source.LastWriteTimeUtc);sha256=(Get-FileHash $dest).Hash.ToLowerInvariant()}
            }
        }
        if(Test-Path "$root/train/complete.json"){$code=0;break}
        if([datetime]::UtcNow -ge $until){$code=75;break}
        Start-Sleep -Seconds 30
    }while($true)
}catch{($_|Out-String)|Set-Content "$out/preserve-failure.txt"}finally{[IO.File]::WriteAllText("$out/preserve-exit.txt",[string]$code)}
exit $code
