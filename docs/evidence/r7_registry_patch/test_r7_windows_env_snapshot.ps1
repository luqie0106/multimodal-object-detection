# CPU-only test for Test-PendingFileRenameOperations in run_mmd_r7_windows.ps1.
# Run on Windows PowerShell 7: pwsh -NoProfile -File tests/test_r7_windows_env_snapshot.ps1
$ErrorActionPreference = 'Stop'
$launcher = Join-Path (Split-Path $PSScriptRoot -Parent) 'run_mmd_r7_windows.ps1'
$ast = [Management.Automation.Language.Parser]::ParseFile($launcher, [ref]$null, [ref]$null)
$definition = $ast.Find({ param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and
    $node.Name -eq 'Test-PendingFileRenameOperations' }, $true)
if (!$definition) { throw 'Test-PendingFileRenameOperations is not defined in run_mmd_r7_windows.ps1' }
. ([scriptblock]::Create($definition.Extent.Text))

function Assert([bool]$Condition, [string]$Message) { if (!$Condition) { throw "ASSERTION FAILED: $Message" } }

Assert ((Test-PendingFileRenameOperations -ReadValue { $null }) -eq $false) 'absent value must be false'
Assert ((Test-PendingFileRenameOperations -ReadValue { [string[]]@() }) -eq $false) 'empty value must be false'
Assert ((Test-PendingFileRenameOperations -ReadValue { [string[]]@('\??\C:\old.tmp', '') }) -eq $true) 'present value must be true'
$caught = $null
try { [void](Test-PendingFileRenameOperations -ReadValue { throw [UnauthorizedAccessException]::new('registry denied') }) }
catch { $caught = $_.Exception }
Assert ($caught -is [UnauthorizedAccessException]) 'a real query exception must propagate'

# The default reader runs against the real registry: it must return a bool without throwing.
Assert ((Test-PendingFileRenameOperations) -is [bool]) 'default registry reader must return a bool'
Write-Host 'PendingFileRenameOperations absent/empty/present/exception checks PASS'
