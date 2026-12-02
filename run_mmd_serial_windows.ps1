#Requires -Version 7.0
param([Parameter(Mandatory)][ValidateSet('Start','Run','Status')][string]$Mode)
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue';Set-Location $PSScriptRoot
$root=Join-Path $PSScriptRoot 'runs/ops/r33-c1x-serial';$task='R33-C1X-Serial-20261202'
function Record($p,$v){[IO.File]::WriteAllText("$p.tmp",(ConvertTo-Json -InputObject $v -Depth 30)+"`n");[IO.File]::Move("$p.tmp",$p,$true)}
function Read($p){Get-Content -LiteralPath $p -Raw|ConvertFrom-Json -AsHashtable}
function Hash($p){(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant()}
if($Mode -eq 'Status'){
    if(Test-Path "$root/exit_code.txt"){"Workload exit code: $([int](Get-Content "$root/exit_code.txt" -Raw)); logs: $root/stdout.log, $root/stderr.log"}
    else{"Launch status: $((Get-ScheduledTask -TaskName $task).State); logs: $root/stdout.log, $root/stderr.log; state: $root/state.json"};exit 0
}
if($Mode -eq 'Start'){
    if((Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) -or (Test-Path "$root/request.json")){throw 'Serial deployment already exists; no duplicate launch'}
    $null=New-Item -ItemType Directory $root -Force
    $files=@('run_mmd_serial_windows.ps1','r33_serial_policy.json','r33_continue.py','r33_deimv2.py','r33_score.py','mmd_r33_best93.json','r34_x_full.py','r34_export.py','r34_evaluate.py','run_mmd_r34_windows.ps1','run_mmd_r34_stage_windows.ps1','r5a_windows_process.ps1','r18_windows_gpu.ps1')
    $hashes=@{};foreach($f in $files){$hashes[$f]=Hash $f}
    Record "$root/request.json" @{authorized=$true;code=$hashes;policy=(Read 'r33_serial_policy.json');created_utc=[datetime]::UtcNow.ToString('o')}
    $line='/d /s /c ""{0}" -NoProfile -NonInteractive -File "{1}" -Mode Run 1>"{2}" 2>"{3}""' -f (Get-Process -Id $PID).Path,$PSCommandPath,"$root/stdout.log","$root/stderr.log"
    $action=New-ScheduledTaskAction -Execute $env:ComSpec -Argument $line -WorkingDirectory $PSScriptRoot
    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    try{Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings|Out-Null;Start-ScheduledTask -TaskName $task}
    catch{Record "$root/failure.json" @{reason=($_|Out-String)};Record "$root/exit_code.txt" 80;throw}
    "Launch status: started $task; logs: $root/stdout.log, $root/stderr.log; exit: $root/exit_code.txt";exit 0
}
$code=80;$lock=$null;$mutex=$null;$owned=$false;$awake=$false
function State($stage,$detail){Record "$root/state.json" @{utc=[datetime]::UtcNow.ToString('o');pid=$PID;stage=$stage;detail=$detail}}
function Check-Code{foreach($f in $req.code.Keys){if((Hash $f) -cne $req.code[$f]){throw "Changed deployed source: $f"}}}
function Check-Exit($c,$label){if($c -ne 0){throw "$label failed: exit $c"}}
function Child($label,$py,$argv,[bool]$gpu,[long]$deadline){
    Check-Code;State $label @{gpu=$gpu;argv=$argv};$sd="$root/steps/$label";$null=New-Item -ItemType Directory $sd -Force
    try{
        if($gpu){
            $mutex=[Threading.Mutex]::new($false,'Local\MMD-R5A-GPU');try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
            if(!$owned){throw 'GPU mutex busy; no takeover'}
            $busy=@(Get-ScheduledTask|Where-Object {$_.TaskName -like 'MMD*' -and $_.State -in @('Running','Queued')}|ForEach-Object TaskName)
            $python=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -OperationTimeoutSec 10|ForEach-Object ProcessId)
            $gpuP=@(Get-R18BlockingGpuProcesses);Record "$sd/admission.json" @{tasks=$busy;python=$python;gpu=$gpuP}
            if($busy.Count -or $python.Count -or $gpuP.Count){throw 'Competing workload; stop without killing it'}
        }
        $env:CUDA_VISIBLE_DEVICES=if($gpu){'0'}else{'-1'}
        $r=Invoke-R5AChildProcess -PythonPath $py -PythonArgs ([string[]]$argv) -WorkingDirectory $PSScriptRoot -StdoutPath "$sd/stdout.log" -StderrPath "$sd/stderr.log" -DeadlineUtc $deadline -PollSeconds 10
        Record "$sd/process.json" $r;$c=if(!$r.CleanupOk){81}elseif($r.TimedOut){75}else{[int]$r.Code};Record "$sd/exit_code.txt" $c;Check-Exit $c $label
    }finally{if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()};$mutex=$null;$owned=$false}
}
function Wait-TaskSettled($name){
    $until=[datetime]::UtcNow.AddMinutes(2)
    while((Get-ScheduledTask -TaskName $name).State -in @('Running','Queued')){
        if([datetime]::UtcNow -ge $until){throw "Completed workload task did not settle: $name"}
        Start-Sleep -Seconds 1
    }
}

function Wait-Original{
    $a="$($p.r33_root)/attempts/$($p.r33_attempt)";$until=[datetime]::UtcNow.AddHours(4)
    State 'waiting-r33' @{attempt=$p.r33_attempt;exit_file="$a/exit_code.txt"}
    while(!(Test-Path "$a/exit_code.txt")){
        $state=(Get-ScheduledTask -TaskName "MMD-R33-Best93-$($p.r33_attempt)").State
        if($state -notin @('Running','Queued')){Start-Sleep -Seconds 5;if(!(Test-Path "$a/exit_code.txt")){throw 'R33 stopped without durable exit record'}}
        if([datetime]::UtcNow -ge $until){throw 'R33 wait deadline exceeded; no restart or C1 launch'}
        Start-Sleep -Seconds 30
    };Check-Exit ([int](Get-Content "$a/exit_code.txt" -Raw)) 'original R33 full fit/export/score chain'
    Wait-TaskSettled "MMD-R33-Best93-$($p.r33_attempt)"
}
function Read-Phase($folder){
    $r=Read "$folder/evaluation/report.json";if($r.exit_code -ne 0){throw 'Invalid phase evaluation receipt'}
    $e=@(Get-ChildItem "$folder/train/epoch-*.json"|Sort-Object Name|ForEach-Object {Read $_.FullName})
    if($e.Count -lt 3){throw 'Need three complete native validation epochs'}
    $tail=@($e|Select-Object -Last 3);$native=100*($tail[-1].native.coco_eval_bbox[0]-$tail[0].native.coco_eval_bbox[0]);$ap75=100*($tail[-1].native.coco_eval_bbox[2]-$tail[0].native.coco_eval_bbox[2])
    $best=($e|ForEach-Object {[double]$_.native.coco_eval_bbox[0]}|Measure-Object -Maximum).Maximum
    return @{below_window_best_pp=100*($best-$e[-1].native.coco_eval_bbox[0]);root=$folder;epoch=[int]$e[-1].epoch;native_trend_pp=$native;ap75_trend_pp=$ap75;single=[double]$r.results.single_nms70.metrics.'mAP50-95';fusion=[double]$r.results.R33.metrics.'mAP50-95';fusion_v16_pp=[double]$r.fusion_vs_oof.V16.delta_pp.'mAP50-95';single_old_final_pp=[double]$r.single_vs_r28.Final100.single_nms70.delta_pp.'mAP50-95';report_sha256=(Hash "$folder/evaluation/report.json")}
}
function Retain($phase){
    if($phase.fusion_v16_pp -gt $p.retain_fusion_delta_pp_above){
        $d="$root/retained/epoch-$($phase.epoch)";$null=New-Item -ItemType Directory $d -Force
        foreach($f in @('endpoint/report.json','endpoint/candidates.json.gz','evaluation/report.json','evaluation/R33.json.gz','train/complete.json')){
            $name=$f.Replace('/','-');Copy-Item -LiteralPath "$($phase.root)/$f" -Destination "$d/$name"
        }
        Record "$d/retained.json" @{phase=$phase;checkpoint_directory="$($phase.root)/train";checkpoint_policy='all phase epochs retained; no cleanup';candidate_sha256=(Hash "$d/endpoint-candidates.json.gz");evaluation_sha256=(Hash "$d/evaluation-report.json")}
    }
}
function Start-Stage($stage,[bool]$gpu){
    Check-Code;$argv=@('-Mode','Start','-Stage',$stage);if($gpu){$argv+='-GpuAuthorized'}
    $line=(& ./run_mmd_r34_stage_windows.ps1 @argv|Out-String);Check-Exit $LASTEXITCODE "C1 $stage launch";$line|Out-Host
    $a=[regex]::Match($line,'attempt-\d{8}T\d{9}Z-[0-9a-f]{8}').Value;if(!$a){throw "No C1 $stage attempt returned"}
    & ./run_mmd_r34_stage_windows.ps1 -Mode Wait -Attempt $a|Out-Host;Check-Exit $LASTEXITCODE "C1 $stage workload";Wait-TaskSettled "MMD-R34-Stage-$a";return $a
}
try{
    $null=New-Item -ItemType File "$root/run.started"
    $lock=[IO.File]::Open("$root/controller.lock",'OpenOrCreate','ReadWrite','None');$req=Read "$root/request.json";$p=$req.policy
    if(!$req.authorized -or $p.schema -cne 'mmd-r33-c1x-serial-v1'){throw 'Missing serial authorization'};Check-Code
    . ./r5a_windows_process.ps1;. ./r18_windows_gpu.ps1
    Add-Type -Name Power -Namespace MmdSerial -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    if(![MmdSerial.Power]::SetThreadExecutionState([uint32]2147483649)){throw 'Sleep hold failed'};$awake=$true
    $env:PYTHONUTF8='1';$env:PYTHONPATH=$PSScriptRoot
    foreach($n in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')){[Environment]::SetEnvironmentVariable($n,'2','Process')}
    $deim=Join-Path $PSScriptRoot '.r11-envs/deim/Scripts/python.exe';$fusion='C:/Users/96451/.conda/envs/fusion/python.exe'
    Wait-Original
    $phase=Read-Phase $p.r33_root;$previous=$null;$goC1=$true
    while($true){
        Retain $phase
        $g=@{near_window_best=($phase.below_window_best_pp -le $p.maximum_native_below_window_best_pp);native_trend=($phase.native_trend_pp -ge $p.minimum_native_trend_pp);ap75_trend=($phase.ap75_trend_pp -ge $p.minimum_ap75_trend_pp);fusion=($phase.fusion_v16_pp -ge $p.minimum_fusion_vs_v16_pp);single=($phase.single_old_final_pp -gt $p.minimum_single_vs_old_final_pp)}
        if($previous){$g.fusion_increment=(100*($phase.fusion-$previous.fusion) -ge $p.later_minimum_fusion_increment_pp);$g.single_increment=(100*($phase.single-$previous.single) -ge $p.later_minimum_single_increment_pp)}
        $extend=@($g.Values|Where-Object {!$_}).Count -eq 0
        Record "$root/decision-epoch-$($phase.epoch).json" @{phase=$phase;previous=$previous;gates=$g;extend=$extend;policy=$p}
        if(!$extend){State 'switch-c1' @{reason='trend or fixed single/fusion gate not met';phase=$phase};break}
        if($phase.epoch -ge $p.maximum_extension_epoch){$goC1=$false;State 'retained-stop' @{reason='bounded extension budget reached while still improving; do not force-switch to C1';phase=$phase};break}
        $target=$phase.epoch+[int]$p.block_epochs;$out="runs/ops/r33-extension-$target";$parent="$($phase.root)/train"
        $deadline=[DateTimeOffset]::UtcNow.AddHours(2).ToUnixTimeSeconds()
        foreach($s in @('prepare','fit','collect','score')){
            $py=if($s -eq 'score'){$fusion}else{$deim};Child "r33-$target-$s" $py @('r33_continue.py',$s,'--parent',$parent,'--output',$out) ($s -in @('fit','collect')) $deadline
        }
        $previous=$phase;$phase=Read-Phase $out
    }
    if($goC1){
        Check-Code;State 'c1-gpu-smoke-and-fit' @{recipe='fixed existing Train2000 Final100';automatic=$true}
        & ./run_mmd_r34_windows.ps1 -Mode Start -GpuAuthorized;Check-Exit $LASTEXITCODE 'C1 Start'
        & ./run_mmd_r34_windows.ps1 -Mode Wait;Check-Exit $LASTEXITCODE 'C1 smoke/fit';Wait-TaskSettled 'MMD-R34-X-Train2000'
        State 'c1-export' @{};$collect=Start-Stage 'collect' $true
        State 'c1-score' @{collect=$collect};$scoreAttempt=Start-Stage 'score' $false
        Record "$root/c1-complete.json" @{train=(Read 'runs/ops/r34-x-full/train/complete.json');score_attempt=$scoreAttempt;score_report="runs/ops/r34-x-full/evaluations/$scoreAttempt/report.json";training_overlap=$true;selection='fixed Final100 EMA; training-internal score cannot change candidate'}
        State 'complete' @{c1_score=$scoreAttempt;retained_r33="$root/retained"}
    };$code=0
}catch{Record "$root/failure.json" @{utc=[datetime]::UtcNow.ToString('o');reason=($_|Out-String);state_file="$root/state.json"};State 'failed' @{reason='see failure.json; no retry or fallback'} }finally{
    if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()};if($awake){[void][MmdSerial.Power]::SetThreadExecutionState([uint32]2147483648)};if($lock){$lock.Dispose()};Record "$root/exit_code.txt" $code
}
exit $code
