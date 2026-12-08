#Requires -Version 7.0
# Actual launcher fixtures use only mocked child processes and reject R10 before
# mutex acquisition: no tasks, Python environment, network or CUDA are launched.
$ErrorActionPreference='Stop'
& "$PSScriptRoot/test_r12_windows_runtime.ps1"
if(!$?){throw 'R12 RF-only runtime fixture failed'}
. "$PSScriptRoot/../r5a_windows_queue.ps1"
if((Get-R5AFailure 1 'NotImplementedError: custom transform API').Classification -ne 'PYTHON_ERROR'){
 throw 'A Python API failure was misclassified as an OOM'
}
'RFOnly isolation/R10 gate and PYTHON_ERROR classification checks passed.'
