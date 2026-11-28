#Requires -Version 7.0
# Run the real R12 launcher in disposable child PowerShell processes. All process
# launches are mocked; GPU/task helpers are sentinels that fail if touched.
$ErrorActionPreference='Stop'
$repo=Split-Path $PSScriptRoot -Parent
$launcher=Join-Path $repo 'run_mmd_r12_windows.ps1'
$engine=(Get-Process -Id $PID).Path
$source=Get-Content -LiteralPath $launcher -Raw

function Get-ArrayItems([string]$Name){
    $pattern='(?s)\$'+[regex]::Escape($Name)+'=@\((.*?)\)'
    $match=[regex]::Match($source,$pattern)
    if(!$match.Success){throw "Cannot locate CodeIdentity file array $Name"}
    return @([regex]::Matches($match.Groups[1].Value,"'([^']+)'") | ForEach-Object {$_.Groups[1].Value})
}
$common=Get-ArrayItems 'commonFiles'
$deim=Get-ArrayItems 'deimFiles'
$rf=Get-ArrayItems 'rfFiles'
$sourceFiles=@($common)+$deim+$rf

function Get-FixtureIdentity([string]$Root){
    $joined=($sourceFiles | ForEach-Object {
        $path=Join-Path $Root $_
        if(Test-Path -LiteralPath $path){"$_=$((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash)"}
        else{"$_=MISSING"}
    }) -join "`n"
    return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($joined)))
}

function New-Fixture {
    $root=Join-Path ([IO.Path]::GetTempPath()) ('r12-runtime-'+[guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $root | Out-Null
    foreach($file in $sourceFiles){
        $target=Join-Path $root $file
        $parent=Split-Path -Parent $target
        if($parent -and !(Test-Path $parent)){New-Item -ItemType Directory -Path $parent -Force | Out-Null}
        $origin=Join-Path $repo $file
        if(Test-Path -LiteralPath $origin){Copy-Item -LiteralPath $origin -Destination $target -Force}
        else{Set-Content -LiteralPath $target -Value "fixture placeholder: $file"}
    }

    @'
 $script:mockRoot=$PSScriptRoot
function Invoke-R5AChildProcess {
 param($PythonPath,$PythonArgs,$WorkingDirectory,$StdoutPath,$StderrPath,$PollSeconds,$OnPoll)
 $entry=@{python=$PythonPath;args=@($PythonArgs);cwd=$WorkingDirectory} | ConvertTo-Json -Compress
 Add-Content -LiteralPath (Join-Path $script:mockRoot 'mock-child.jsonl') -Value $entry
 Set-Content -LiteralPath $StdoutPath ($PythonArgs -join ' ')
 Set-Content -LiteralPath $StderrPath ''
 return [pscustomobject]@{Code=0;CleanupOk=$true;RootPid=0}
}
function Invoke-R5ANvidiaQuery { Set-Content (Join-Path $script:mockRoot 'gpu-touched') 'Invoke-R5ANvidiaQuery'; throw 'GPU helper must not run in CPU gate test' }
function Get-R5AResourceHealth { Set-Content (Join-Path $script:mockRoot 'gpu-touched') 'Get-R5AResourceHealth'; throw 'GPU helper must not run in CPU gate test' }
function Wait-R5AResourceRecovery { Set-Content (Join-Path $script:mockRoot 'gpu-touched') 'Wait-R5AResourceRecovery'; throw 'GPU helper must not run in CPU gate test' }
'@ | Set-Content -LiteralPath (Join-Path $root 'r5a_windows_process.ps1')
    @'
function Get-R5AFailure([long]$Code,[string]$EvidenceText) { return @{Classification='PYTHON_ERROR';Evidence='mock child failure'} }
'@ | Set-Content -LiteralPath (Join-Path $root 'r5a_windows_queue.ps1')

    foreach($path in @(
        'runs/data/mmd-r11-coco/manifest.json',
        'weights/pretrained/deim/registry.json',
        'runs/data/mmd-r12-rf/manifest.json',
        'weights/pretrained/rfdetr/registry.json',
        '.r12-envs/rfdetr/environment.json'
    )){
        $target=Join-Path $root $path;New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
        Set-Content -LiteralPath $target -Value '{}'
    }
    $compliance=Join-Path $root 'weights/pretrained/rfdetr/compliance.json'
    Set-Content -LiteralPath $compliance -Value (@{approved=$true;evidence='mock approved evidence';lineage='DINOv2 LVD-142M + official COCO'} | ConvertTo-Json)
    return $root
}

function Set-Plan([string]$Root,[string]$Kind,[string]$Id,[string]$Identity,[bool]$AutoAdmit=$false){
    $job=Join-Path $Root "runs/val/mmd-r12-jobs/job-$Id"
    New-Item -ItemType Directory -Path $job -Force | Out-Null
    @{job_id=$Id;kind=$Kind;after_r10_job_id='20990101-000001';profile=$null;rf_profile=$null;auto_admit=$AutoAdmit;code_identity=$Identity} |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $job 'plan.json')
    return $job
}

function Invoke-Fixture([string]$Root,[string]$Kind,[string]$Id,[int]$ExpectedExit){
    $stdout=Join-Path $Root "child-$Id.stdout.txt";$stderr=Join-Path $Root "child-$Id.stderr.txt"
    $argv=@('-NoProfile','-NonInteractive','-File',(Join-Path $Root 'run_mmd_r12_windows.ps1'),'-Mode','Run','-Kind',$Kind,'-JobId',$Id)
    & $engine @argv 1> $stdout 2> $stderr
    if($LASTEXITCODE -ne $ExpectedExit){
        $out=if(Test-Path $stdout){Get-Content $stdout -Raw}else{''};$err=if(Test-Path $stderr){Get-Content $stderr -Raw}else{''}
        throw "R12 child $Kind exited $LASTEXITCODE, expected $ExpectedExit. stdout=$out stderr=$err"
    }
    return (Join-Path $Root "runs/val/mmd-r12-jobs/job-$Id")
}

function Assert-NoGpu([string]$Root){if(Test-Path (Join-Path $Root 'gpu-touched')){throw 'A CPU-only case reached a GPU helper'}}

$fixture=New-Fixture
try{
    # AST parse the copied, runnable script before exercising its real lifecycle.
    $tokens=$null;$errors=$null
    [System.Management.Automation.Language.Parser]::ParseFile((Join-Path $fixture 'run_mmd_r12_windows.ps1'),[ref]$tokens,[ref]$errors) | Out-Null
    if($errors.Count){throw ($errors | ForEach-Object {$_.Message} | Out-String)}

    $identity=Get-FixtureIdentity $fixture
    foreach($case in @(
        @{kind='RFSetup';args=@('r12_rf_setup.py','setup');python='.r11-envs/deim/Scripts/python.exe'},
        @{kind='RFWeights';args=@('r12_rf_setup.py','weights');python='.r12-envs/rfdetr/Scripts/python.exe'},
        @{kind='Prepare';args=@('r12_rfdetr.py','prepare');python='.r11-envs/deim/Scripts/python.exe'}
    )){
        $id='20990101-{0:d6}' -f ((Get-Random -Minimum 1 -Maximum 999999))
        $job=Set-Plan $fixture $case.kind $id $identity
        $null=Invoke-Fixture $fixture $case.kind $id 0
        $mock=Get-Content (Join-Path $fixture 'mock-child.jsonl') | ForEach-Object {$_ | ConvertFrom-Json} | Where-Object {$_.args -contains $case.args[1]} | Select-Object -Last 1
        if(!$mock -or ([string]$mock.python).Replace('/','\') -notlike "*$($case.python.Replace('/','\'))"){throw "Wrong mocked interpreter or child command for $($case.kind)"}
        foreach($arg in $case.args){if($mock.args -notcontains $arg){throw "Missing $arg in mocked $($case.kind) call"}}
        $status=Get-Content (Join-Path $job 'status.json') -Raw | ConvertFrom-Json
        if($status.state -ne 'completed' -or (Get-Content (Join-Path $job 'exit_code.txt') -Raw).Trim() -ne '0'){throw "$($case.kind) did not persist a successful job result"}
        Assert-NoGpu $fixture
    }

    # Queue with approved evidence but no DEIM/RF admissions must stop before
    # dependency wait, GPU query, health probe, or any child process invocation.
    $id='20990101-100001';$job=Set-Plan $fixture 'Queue' $id (Get-FixtureIdentity $fixture)
    $before=if(Test-Path (Join-Path $fixture 'mock-child.jsonl')){(Get-Content (Join-Path $fixture 'mock-child.jsonl')).Count}else{0}
    $null=Invoke-Fixture $fixture 'Queue' $id 80
    $failure=Get-ChildItem (Join-Path $job 'failure-*.txt') | Get-Content -Raw
    if($failure -notmatch 'Queue preflight: no matching deim'){throw 'Queue did not fail on the missing DEIM admission before GPU ownership'}
    $after=if(Test-Path (Join-Path $fixture 'mock-child.jsonl')){(Get-Content (Join-Path $fixture 'mock-child.jsonl')).Count}else{0}
    if($after -ne $before){throw 'Queue launched a child before rejecting missing admissions'}
    Assert-NoGpu $fixture

    # RF compliance is also a pre-GPU gate.
    $compliance=Join-Path $fixture 'weights/pretrained/rfdetr/compliance.json'
    Set-Content -LiteralPath $compliance -Value (@{approved=$false;evidence='';lineage='DINOv2 LVD-142M + official COCO'} | ConvertTo-Json)
    $id='20990101-100002';$job=Set-Plan $fixture 'Queue' $id (Get-FixtureIdentity $fixture)
    $before=if(Test-Path (Join-Path $fixture 'mock-child.jsonl')){(Get-Content (Join-Path $fixture 'mock-child.jsonl')).Count}else{0}
    $null=Invoke-Fixture $fixture 'Queue' $id 80
    $failure=Get-ChildItem (Join-Path $job 'failure-*.txt') | Get-Content -Raw
    if($failure -notmatch 'RF-DETR is gated'){throw 'Queue did not reject unapproved RF compliance evidence'}
    $after=if(Test-Path (Join-Path $fixture 'mock-child.jsonl')){(Get-Content (Join-Path $fixture 'mock-child.jsonl')).Count}else{0}
    if($after -ne $before){throw 'Queue launched a child before rejecting RF compliance'}
    Assert-NoGpu $fixture

    # RFOnly must enter only RF CPU preflight, without DEIM/TTA admissions.
    # An unsuccessful completed R10 dependency stops this fixture before mutex/GPU helpers.
    Set-Content -LiteralPath $compliance -Value (@{approved=$true;evidence='mock approved evidence';lineage='DINOv2 LVD-142M + official COCO'} | ConvertTo-Json)
    $dependency=Join-Path $fixture 'runs/val/mmd-r10-rtdetr-full-jobs/job-20990101-000001'
    New-Item -ItemType Directory -Path $dependency -Force | Out-Null
    Set-Content (Join-Path $dependency 'exit_code.txt') '1'
    @{kind='Train';state='failed'} | ConvertTo-Json | Set-Content (Join-Path $dependency 'status.json')
    $id='20990101-100004';$job=Set-Plan $fixture 'RFOnly' $id (Get-FixtureIdentity $fixture)
    $before=(Get-Content (Join-Path $fixture 'mock-child.jsonl')).Count
    $null=Invoke-Fixture $fixture 'RFOnly' $id 80
    $calls=@(Get-Content (Join-Path $fixture 'mock-child.jsonl') | Select-Object -Skip $before | ForEach-Object {$_ | ConvertFrom-Json})
    if($calls.Count -ne 1 -or $calls[0].args[0] -ne 'r12_rfdetr.py' -or $calls[0].args[1] -ne 'preflight'){throw 'RFOnly invoked DEIM/TTA or skipped RF CPU preflight'}
    $failure=Get-ChildItem (Join-Path $job 'failure-*.txt') | Get-Content -Raw
    if($failure -notmatch 'RTfull dependency did not complete successfully'){throw 'RFOnly did not preserve R10 completion gate'}
    Assert-NoGpu $fixture

    # DEIMOnly requires only the existing DEIM admission, and does not read RF
    # compliance or launch RF/TTA. Failed R10 stops before any GPU helper.
    Remove-Item -LiteralPath $compliance
    $id='20990101-100005';$ci=Get-FixtureIdentity $fixture;$job=Set-Plan $fixture 'DEIMOnly' $id $ci
    $dataHash=(Get-FileHash (Join-Path $fixture 'runs/data/mmd-r11-coco/manifest.json') -Algorithm SHA256).Hash
    $weightsHash=(Get-FileHash (Join-Path $fixture 'weights/pretrained/deim/registry.json') -Algorithm SHA256).Hash
    @{identity=($ci+':L-1024-b2:'+$dataHash+':'+$weightsHash);profile='L-1024-b2'} | ConvertTo-Json | Set-Content (Join-Path $job 'deim-admission.json')
    $before=(Get-Content (Join-Path $fixture 'mock-child.jsonl')).Count
    $null=Invoke-Fixture $fixture 'DEIMOnly' $id 80
    $calls=@(Get-Content (Join-Path $fixture 'mock-child.jsonl') | Select-Object -Skip $before | ForEach-Object {$_ | ConvertFrom-Json})
    if($calls.Count -ne 1 -or $calls[0].args[0] -ne 'r12_preflight.py'){throw 'DEIMOnly invoked RF/TTA or skipped DEIM preflight'}
    $failure=Get-ChildItem (Join-Path $job 'failure-*.txt') | Get-Content -Raw
    if($failure -notmatch 'RTfull dependency did not complete successfully'){throw 'DEIMOnly did not preserve R10 completion gate'}
    Assert-NoGpu $fixture

    # A saved Queue plan is bound to the frozen recipe/source identity.
    $compliance=Join-Path $fixture 'weights/pretrained/rfdetr/compliance.json'
    Set-Content -LiteralPath $compliance -Value (@{approved=$true;evidence='mock approved evidence';lineage='DINOv2 LVD-142M + official COCO'} | ConvertTo-Json)
    $id='20990101-100003';$oldIdentity=Get-FixtureIdentity $fixture;$job=Set-Plan $fixture 'Queue' $id $oldIdentity
    Add-Content -LiteralPath (Join-Path $fixture 'mmd_r12_rfdetr.json') -Value "`n# frozen-config-drift"
    $null=Invoke-Fixture $fixture 'Queue' $id 80
    $failure=Get-ChildItem (Join-Path $job 'failure-*.txt') | Get-Content -Raw
    if($failure -notmatch 'Source changed between scheduling and execution'){throw 'Queue accepted a stale frozen-config identity'}
    Assert-NoGpu $fixture

    Write-Output 'R12 CPU runtime gate checks passed: AST parse, three CPU modes, independent RFOnly/DEIMOnly preflight/R10 dependency gates, missing/unapproved admissions, and frozen-config drift. No task, Python, network, or GPU workload launched.'
}finally{
    Remove-Item -LiteralPath $fixture -Recurse -Force -ErrorAction SilentlyContinue
}
