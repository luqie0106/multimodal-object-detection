# CPU-only: executes the actual Night -Run callback and stage functions with a bound child-process stub.
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$tokens = $null; $errors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile((Join-Path $repo 'run_mmd_r7_rtdetr_windows.ps1'), [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw ($errors | Out-String) }
foreach ($name in @('Invoke-Stage', 'Invoke-RTStage')) {
    $node = $ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name}, $true)
    . ([scriptblock]::Create($node.Extent.Text))
}
. (Join-Path $repo 'r5a_windows_queue.ps1')
function Invoke-R5AChildProcess {
    [CmdletBinding()]param([Parameter(Mandatory)][string]$PythonPath,
        [Parameter(Mandatory)][string[]]$PythonArgs, [string]$WorkingDirectory,
        [string]$StdoutPath, [string]$StderrPath, [int]$PollSeconds, [scriptblock]$OnPoll)
    $script:received = $PythonArgs
    Set-Content $StdoutPath 'stub'; Set-Content $StderrPath ''
    return @{Code=1; CleanupOk=$true}
}
$command = $ast.Find({param($n) $n -is [Management.Automation.Language.CommandAst] -and $n.GetCommandName() -eq 'Invoke-R5AQueue'}, $true)
$runIndex = 0
for ($i=0; $i -lt $command.CommandElements.Count; $i++) {
    if ($command.CommandElements[$i].Extent.Text -eq '-Run') { $runIndex = $i+1; break }
}
$callback = [scriptblock]::Create($command.CommandElements[$runIndex].ScriptBlock.Extent.Text.Trim().Substring(1).TrimEnd().TrimEnd('}'))
$job = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory $job | Out-Null
try {
    $python='python'; $runner='r7_rtdetr_configured.py'; $name='test-night'; $weights='weights/pretrained/rtdetr-l.pt'
    $stopPath=Join-Path $job 'stop.requested'; $Config='mmd_r7_rtdetr_b2_1024_amp.json'; $epochs=100
    # Reproduce the old empty-if output through the same mandatory binder.
    $oldResume = if ($false) { @('--resume') } else { @() }
    if ($null -ne $oldResume) { throw 'Old expression did not reproduce null' }
    $reproduced = $false
    try { Invoke-RTStage 'old-null-args' 'fit' $oldResume | Out-Null }
    catch { $reproduced = $_.Exception.Message -match 'PythonArgs' }
    if (!$reproduced) { throw 'Original PythonArgs binding error did not reproduce' }
    foreach ($checkpoint in @($null, 'last.pt')) {
        $attempt = if ($checkpoint) { 1 } else { 0 }
        $queue = Invoke-R5AQueue -Experiments @('RTDETR-L') -Estimates @{'RTDETR-L'=8} -ExpectedEpochs 100 `
            -Clock {0} -ShouldStop {$false} -Publish {} -Run $callback -Health { @{Ok=$true} } -Inspect {throw 'must not inspect ordinary failure'}
        if ($queue.Code -ne 1 -or $queue.Experiments['RTDETR-L'].State -ne 'FAILED') { throw 'Failure incorrectly classified' }
        Remove-Item (Join-Path $job 'train-attempt-1') -Recurse -Force
        # Exercise recovery argument construction directly, with the same actual callback.
        $result = & $callback 'RTDETR-L' ($attempt+2) $checkpoint
        $expected = @($runner,'fit','--name',$name,'--weights',$weights,'--stop-file',$stopPath,'--config',$Config)
        if ($checkpoint) { $expected += '--resume' }
        if (($received -join '|') -ne ($expected -join '|')) { throw "Unexpected argv: $received" }
        if ($result.Complete) { throw 'Failed training marked complete' }
    }
    # Execute the actual completed-R1 branch; it must only verify the old run.
    $guard = $ast.Find({param($n) $n -is [Management.Automation.Language.IfStatementAst] -and
        $n.Clauses[0].Item1.Extent.Text -eq '$CompletedR1JobId' -and
        $n.Clauses[0].Item2.Extent.Text -match 'r1-full-verification'}, $true)
    if (!$guard) { throw 'Completed-R1 branch is missing' }
    function Publish-Status { param($State) }
    function Invoke-Stage { param($Stage, $PythonArgs)
        if ($Stage -ne 'r1-full-verification' -or $PythonArgs[1] -ne 'verify-r1') { throw 'Unexpected stage in completed-R1 branch' }
        $script:verifiedR1 = $true
        return @{Code=0}
    }
    $CompletedR1JobId='20261125-223518'; $root='runs/val/mmd-r7-rtdetr-jobs'
    $branch = $guard.Clauses[0].Item2.Extent.Text
    & ([scriptblock]::Create($branch.Substring(1, $branch.Length-2)))
    if (!$verifiedR1) { throw 'Completed R1 was not verified' }
    $config = Get-Content (Join-Path $repo $Config) -Raw | ConvertFrom-Json
    if ($config.batch -ne 2 -or $config.imgsz -ne 1024 -or !$config.amp -or $config.epochs -ne 100 -or $config.nbs -ne 16 -or $config.workers -ne 2) { throw 'Frozen configuration changed' }
    Write-Host 'Night initial/recovery argv, mandatory binding, frozen config and failure classification PASS'
} finally { Remove-Item $job -Recurse -Force }
