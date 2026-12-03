param([Parameter(Mandatory=$true)][string]$OutputDirectory)
$ErrorActionPreference='Stop'
Set-Location (Join-Path $PSScriptRoot '../..')
if(Test-Path $OutputDirectory){throw 'Use a new output directory; retained evidence is immutable'}
New-Item -ItemType Directory $OutputDirectory | Out-Null
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$p=Start-Process -FilePath '.r11-envs/deim/Scripts/python.exe' -ArgumentList @('research/r37_scale/smoke.py','--out',$OutputDirectory) -RedirectStandardOutput "$OutputDirectory/stdout.log" -RedirectStandardError "$OutputDirectory/stderr.log" -PassThru
$p.PriorityClass='BelowNormal'
Write-Output "Launched CPU smoke; stdout=$OutputDirectory/stdout.log; stderr=$OutputDirectory/stderr.log"
$p.WaitForExit()
$code=$p.ExitCode
[IO.File]::WriteAllText((Join-Path (Get-Location) "$OutputDirectory/exit_code.txt"),[string]$code)
Write-Output "Final exit code=$code"
exit $code
