param(
    [Parameter(Mandatory=$true)][string]$DatasetZip,
    [string]$PythonExe = '',
    [string]$CacheRoot = '',
    [string]$DataDirectory = 'data/educational',
    [string]$WorkDirectory = 'lab-results',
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
    # Transformers can otherwise prefer a stale inherited cache over HF_HOME.
    Remove-Item Env:TRANSFORMERS_CACHE -ErrorAction SilentlyContinue
}
$env:PYTHONUTF8 = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
function Invoke-PythonChecked {
    param([string[]]$CommandArgs)
    & $PythonExe @CommandArgs
    if ($LASTEXITCODE -ne 0) { throw 'Stage failed. Read the error above; completed groups are preserved. Fix the cause and rerun the same command.' }
}
if (-not (Test-Path -LiteralPath (Join-Path $DataDirectory 'manifest.json'))) {
    Invoke-PythonChecked -CommandArgs @('-m','rule_benchmark.lab_dataset','unpack','--archive',$DatasetZip,'--output',$DataDirectory)
}
Invoke-PythonChecked -CommandArgs @('-m','rule_benchmark.lab_inference','check','--data',$DataDirectory)
$offlineArgs = @()
if ($Offline) { $offlineArgs = @('--offline') }
$cacheCheck = @'
import json, os, sys
from pathlib import Path
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import LocalEntryNotFoundError, EntryNotFoundError
from rule_benchmark.lab_inference import MODELS
offline = sys.argv[1] == 'offline'
for name, spec in MODELS.items():
    def fetch(filename):
        return hf_hub_download(spec['repo'], filename, revision=spec['revision'],
            cache_dir=os.environ.get('HF_HUB_CACHE'), local_files_only=offline)
    print('Checking complete model files: ' + name, flush=True)
    try:
        fetch('config.json')
        try:
            index = json.loads(Path(fetch('model.safetensors.index.json')).read_text())
        except (LocalEntryNotFoundError, EntryNotFoundError):
            fetch('model.safetensors')
        else:
            for shard in sorted(set(index['weight_map'].values())):
                fetch(shard)
    except Exception as error:
        print('Model files unavailable for ' + name + ': ' + str(error), flush=True)
        print('If this cache is incomplete, rerun without -Offline to download the pinned files. Llama needs an authorized Hugging Face login.', flush=True)
        sys.exit(1)
print('Both models have configuration and weight files available.', flush=True)
'@
$cacheMode = 'online'
if ($Offline) { $cacheMode = 'offline' }
Invoke-PythonChecked -CommandArgs @('-c',$cacheCheck,$cacheMode)
if (-not (Test-Path -LiteralPath (Join-Path $WorkDirectory 'protocol.json'))) {
    Invoke-PythonChecked -CommandArgs (@('-m','rule_benchmark.lab_inference','prepare','--data',$DataDirectory,'--work',$WorkDirectory) + $offlineArgs)
}
$preparedProtocol = Get-Content -LiteralPath (Join-Path $WorkDirectory 'protocol.json') -Raw | ConvertFrom-Json
$datasetHash = (Get-FileHash -LiteralPath (Join-Path $DataDirectory 'manifest.json') -Algorithm SHA256).Hash.ToLowerInvariant()
if ($preparedProtocol.dataset_manifest_sha256 -ne $datasetHash) {
    throw 'Work directory belongs to a different dataset; choose a new WorkDirectory.'
}
foreach ($modelName in @('llama','qwen')) {
    Invoke-PythonChecked -CommandArgs (@('-m','rule_benchmark.lab_inference','run','--work',$WorkDirectory,'--model',$modelName,'--smoke','--resume') + $offlineArgs)
}
if ($SmokeOnly) { Write-Output 'Both model smoke runs passed. Rerun without -SmokeOnly for validation and test.'; exit 0 }
foreach ($modelName in @('llama','qwen')) {
    foreach ($splitName in @('validation','test')) {
        Invoke-PythonChecked -CommandArgs (@('-m','rule_benchmark.lab_inference','run','--work',$WorkDirectory,'--model',$modelName,'--split',$splitName,'--resume') + $offlineArgs)
    }
}
Invoke-PythonChecked -CommandArgs @('-m','rule_benchmark.lab_inference','summary','--work',$WorkDirectory)
