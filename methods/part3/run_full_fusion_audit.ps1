param(
    [Parameter(Mandatory=$true)][string]$Assets,
    [Parameter(Mandatory=$true)][string]$Colleague,
    [string]$Out = 'results/part3_full_stack_audit'
)

$ErrorActionPreference = 'Stop'
$pythonExe = Join-Path $Assets '.venv/Scripts/python.exe'

function Invoke-Experiment {
    & $pythonExe -u @args
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed with exit code $LASTEXITCODE" }
}

foreach ($scope in @('validation','test')) {
    Invoke-Experiment methods/part3/run_full_fusion_stack.py --assets $Assets --colleague $Colleague --out $Out --scope $scope
    Invoke-Experiment methods/part3/evaluate_full_fusion_stack.py --out $Out --scope $scope
}
Invoke-Experiment methods/part3/evaluate_full_fusion_pixels.py --assets $Assets --out $Out
Invoke-Experiment methods/part3/time_full_fusion_stack.py --assets $Assets --out $Out
