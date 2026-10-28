param(
    [Parameter(Mandatory=$true)][string]$DatasetZip,
    [string]$PythonExe = '',
    [string]$CacheRoot = '',
    [switch]$Offline,
    [switch]$SmokeOnly
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
if (-not $PythonExe) { $PythonExe = Join-Path $projectRoot '.venv-inference\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonExe)) { throw 'Run setup_lab.ps1 first, or provide -PythonExe for an existing working lab environment.' }
if ($CacheRoot) {
    $env:HF_HOME = $CacheRoot
    $env:HF_HUB_CACHE = Join-Path $CacheRoot 'hub'
    $env:HUGGINGFACE_HUB_CACHE = $env:HF_HUB_CACHE
}
$env:PYTHONUTF8 = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
function Invoke-PythonChecked {
    param([string[]]$CommandArgs)
    & $PythonExe @CommandArgs
    if ($LASTEXITCODE -ne 0) { throw 'Stage failed. Read the error above; completed groups are preserved. Fix the cause and rerun the same command.' }
}
if (-not (Test-Path -LiteralPath 'data/educational/manifest.json')) {
    Invoke-PythonChecked -CommandArgs @('-m','rule_benchmark.lab_dataset','unpack','--archive',$DatasetZip)
}
Invoke-PythonChecked -CommandArgs @('-m','rule_benchmark.lab_inference','check')
$offlineArgs = @()
if ($Offline) { $offlineArgs = @('--offline') }
if (-not (Test-Path -LiteralPath 'lab-results/protocol.json')) {
    Invoke-PythonChecked -CommandArgs (@('-m','rule_benchmark.lab_inference','prepare') + $offlineArgs)
}
foreach ($modelName in @('llama','qwen')) {
    Invoke-PythonChecked -CommandArgs (@('-m','rule_benchmark.lab_inference','run','--model',$modelName,'--smoke','--resume') + $offlineArgs)
}
if ($SmokeOnly) { Write-Output 'Both model smoke runs passed. Rerun without -SmokeOnly for validation and test.'; exit 0 }
foreach ($modelName in @('llama','qwen')) {
    foreach ($splitName in @('validation','test')) {
        Invoke-PythonChecked -CommandArgs (@('-m','rule_benchmark.lab_inference','run','--model',$modelName,'--split',$splitName,'--resume') + $offlineArgs)
    }
}
Invoke-PythonChecked -CommandArgs @('-m','rule_benchmark.lab_inference','summary')
