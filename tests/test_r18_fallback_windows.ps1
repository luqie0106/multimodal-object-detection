#Requires -Version 7.0
param([Parameter(Mandatory)][string]$Output)
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$repo=(Get-Location).Path
if(Test-Path $Output){throw 'Use a fresh regression output'}
New-Item -ItemType Directory $Output | Out-Null
# Execute the exact production functions in isolation; never invoke launcher main,
# task APIs, CUDA, process termination, mutex acquisition or real authorization.
$tokens=$null;$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile("$repo/run_mmd_r18_windows.ps1",[ref]$tokens,[ref]$errors)
if($errors.Count){throw ($errors | Out-String)}
foreach($name in @('Stage','RequireCascadeFallback')){
 $fn=$ast.FindAll({param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst]},$true) | Where-Object Name -eq $name
 if(@($fn).Count -ne 1){throw "Cannot isolate production function $name"}
 . ([scriptblock]::Create($fn.Extent.Text))
}
function State {}
function ApprovalCheck {
 if($script:scenario -in @('authorization-before-launch','authorization-revoked')){
  if($script:scenario -eq 'authorization-before-launch' -or $script:childCalls -gt 0){throw 'Injected authorization failure'}
 }
 return @{operations=@('cascade_smoke','c2_smoke')}
}
function Snapshot([bool]$owned){
 if($script:scenario -eq 'query-before-launch' -or ($script:childCalls -gt 0 -and $script:scenario -eq 'query-after-failure')){throw 'Injected query failure'}
 $pids=if($script:scenario -eq 'gpu-not-released' -or ($script:childCalls -gt 0 -and $script:scenario -eq 'residual-gpu')){@(123)}else{@()}
 $processes=if($script:childCalls -gt 0 -and $script:scenario -eq 'residual-process'){@(@{ProcessId=456})}else{@()}
 @{process_query_ok=$true;gpu_query_ok=$true;gpu_mutex_free=($script:scenario -ne 'lease-lost');duplicate_downstream=$false;upstream_task_running=$false;upstream_processes=$processes;gpu_compute_pids=$pids} | ConvertTo-Json -Depth 4 | Set-Content "$job/live.json"
}
function Get-R5AResourceHealth {return @{Ok=($script:scenario -ne 'resource-failure')}}
function Invoke-R5AChildProcess {
 param($PythonPath,$PythonArgs,$WorkingDirectory,$StdoutPath,$StderrPath,$PollSeconds)
 $script:childCalls++
 if($script:scenario -eq 'launcher-unknown'){throw 'Injected child-launch error'}
 $dir=Split-Path $StdoutPath -Parent;New-Item -ItemType Directory $dir -Force | Out-Null
 Set-Content $StdoutPath 'Synthetic CPU-only stage-result regression; no CUDA execution'
 Set-Content $StderrPath 'Injected Cascade admission or control failure'
 $index=[Array]::IndexOf($PythonArgs,'--failure-report')
 if($index -ge 0 -and $script:scenario -ne 'missing-report'){
  $mode=$PythonArgs[1];$label=$PythonArgs[[Array]::IndexOf($PythonArgs,'--stage-id')+1]
  @{schema='mmd-r18-cascade-failure-v1';stage=$label;mode=$mode;exit_code=1;
    fallback_eligible=($script:scenario -ne 'unknown-runtime');exception_type='CascadeAdmissionError';
    reason='Insufficient measured CUDA headroom: validation (synthetic fixture)';
    runtime_sha256=$(if($script:scenario -eq 'identity-mismatch'){'changed'}else{(Get-FileHash r18_cascade.py -Algorithm SHA256).Hash.ToLower()})} |
    ConvertTo-Json | Set-Content $PythonArgs[$index+1]
 }
 if($script:scenario -eq 'stop-request'){Set-Content "$job/stop.requested" stop}
 return [pscustomobject]@{Code=$(if($script:scenario -eq 'unknown-exit'){2}else{1});CleanupOk=($script:scenario -ne 'cleanup-failure');
   ActiveProcessesAfterCleanup=$(if($script:scenario -eq 'cleanup-failure'){1}else{0});
   TimedOut=($script:scenario -eq 'timeout');JobQueryError=$(if($script:scenario -eq 'cleanup-query'){'query failed'}else{$null})}
}
$results=@()
foreach($scenario in @('admission-failure','authorization-before-launch','authorization-revoked','query-before-launch',
 'query-after-failure','gpu-not-released','residual-gpu','residual-process','lease-lost','resource-failure',
 'stop-request','cleanup-failure','cleanup-query','timeout','launcher-unknown','missing-report','unknown-runtime','identity-mismatch','unknown-exit','score-failure')){
 $script:scenario=$scenario;$script:childCalls=0;$script:cascadeFailure=@{label='stale-prior-failure'};$script:stages=@{};$Resume=$false
 $job="$Output/$scenario";New-Item -ItemType Directory "$job/logs" -Force | Out-Null
 $label=if($scenario -eq 'score-failure'){'cascade-smoke-score'}else{'cascade-smoke-admit'}
 $caught=$false;$fallback=$false;$reason=''
 try{Stage $label 'unused-python' @('r18_cascade.py','admit','--output','unused')}catch{
  $caught=$true
  try{RequireCascadeFallback;$fallback=$true}catch{$reason=$_.Exception.Message}
 }
 if(!$caught){throw "Fixture did not fail stage: $scenario"}
 if($fallback -ne ($scenario -eq 'admission-failure')){throw "Wrong fallback decision: $scenario / $fallback"}
 if($fallback -and !(Test-Path "$job/cascade-fallback.json")){throw 'Missing bound fallback evidence'}
 $results+=@{scenario=$scenario;fallback=$fallback;child_calls=$script:childCalls;reason=$reason;passed=$true}
}
@{passed=$true;cases=$results;production_functions=@('Stage','RequireCascadeFallback');
 launcher_sha256=(Get-FileHash run_mmd_r18_windows.ps1 -Algorithm SHA256).Hash.ToLower();
 scope='CPU-only injected process results executing exact production functions; no real CUDA failure claimed';
 tasks_registered=$false;cuda_executed=$false} | ConvertTo-Json -Depth 8 | Set-Content "$Output/result.json"
"R18 fallback regression passed: $($results.Count) cases; logs: $Output; final exit code: 0"
