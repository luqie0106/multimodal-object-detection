param([string]$Output='runs/research/mmd-r42/receipt-01')
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
if(Test-Path $Output){throw "Existing receipt $Output"}
New-Item -ItemType Directory -Path $Output | Out-Null
$records=@()
foreach($attempt in @('audit-01','summary-01','budget-01')) {
    $base="runs/research/mmd-r42/$attempt"
    $code=[int](Get-Content "$base/logs/exit_code.txt" -Raw)
    if($code -ne 0){throw "$attempt failed: $code"}
    $stderr=Get-Content "$base/logs/stderr.log"
    $errors=@($stderr | Where-Object {$_ -match 'Traceback|Error:|Exception:'})
    $warnings=@($stderr | Where-Object {$_ -match 'Warning:'} | Group-Object | ForEach-Object {@{message=$_.Name;count=$_.Count}})
    $files=@('launch.json','logs/stdout.log','logs/stderr.log','logs/exit_code.txt')
    if($attempt -eq 'summary-01'){$files+=@('evidence/audit_summary.json','evidence/derived.json','evidence/manifest.json')}
    else{$files+='evidence/report.json'}
    $records+=@{attempt=$attempt;exit_code=$code;error_lines=$errors;warning_types=$warnings;
        task=Get-ScheduledTask -TaskName "MMD-R42-$attempt" | Select-Object TaskName,State;
        task_info=Get-ScheduledTaskInfo -TaskName "MMD-R42-$attempt" | Select-Object LastTaskResult,LastRunTime;
        files=@($files | ForEach-Object {$p=Join-Path $base $_; @{path=$p;bytes=(Get-Item $p).Length;sha256=(Get-FileHash $p -Algorithm SHA256).Hash.ToLower()}})}
}
$preserve=@{
    'mmd_r38_round8_production.json'='f97c1937166a7f2deca61a4cc5fac49ca5140af184a48a7106c471c02d2ef5e7';
    'runs/ops/r38-round8-production/delivery-final/V26/results.zip'='e00128f61723947800c9dd1de35ed682b7a637f6976410014a3552bba9f36adb';
    'runs/ops/r38-round8-production/delivery-final/V26/project_version.zip'='50473e8505b4e83729655856110a8b84f46ccfe826550863ad09fe25a2bda2f1'
}
$kept=@()
foreach($p in $preserve.Keys){
    $hash=(Get-FileHash $p -Algorithm SHA256).Hash.ToLower()
    if($hash -ne $preserve[$p]){throw "V26 preservation hash mismatch: $p"}
    $kept+=@{path=$p;sha256=$hash;bytes=(Get-Item $p).Length;scope='bytes only; no Test prediction parsing or scoring'}
}
$sources=@(Get-ChildItem research/r42 -File | ForEach-Object {@{path=$_.FullName;sha256=(Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower()}})
@{utc=[datetime]::UtcNow.ToString('o');attempts=$records;preserved=$kept;sources=$sources;
  python=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" | Select-Object ProcessId,CommandLine);
  resource='Windows CPU; no workload stopped or modified; teammate R39 not contacted';exit_code=0} | ConvertTo-Json -Depth 10 | Set-Content "$Output/receipt.json"
"Receipt status: complete; path=$Output/receipt.json; exit code=0"
