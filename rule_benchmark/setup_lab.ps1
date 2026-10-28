param([string]$PythonExe = '')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$environmentPath = Join-Path $projectRoot '.venv-inference'
if (-not (Test-Path -LiteralPath $environmentPath)) {
    if ($PythonExe) { & $PythonExe -m venv $environmentPath }
    else { & py -3.11 -m venv $environmentPath }
    if ($LASTEXITCODE -ne 0) { throw 'Creating Python 3.11 environment failed. Supply -PythonExe with an installed Python 3.11 executable.' }
}
$pythonPath = Join-Path $environmentPath 'Scripts\python.exe'
& $pythonPath -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed.' }
& $pythonPath -m pip install -r (Join-Path $PSScriptRoot 'requirements-lab.txt')
if ($LASTEXITCODE -ne 0) { throw 'Inference dependency installation failed.' }
& $pythonPath -c 'from rule_benchmark.lab_inference import gpu_check; gpu_check()'
if ($LASTEXITCODE -ne 0) { throw 'GPU check failed. Check the NVIDIA driver before downloading weights.' }
Write-Output ('Ready: ' + $pythonPath)
