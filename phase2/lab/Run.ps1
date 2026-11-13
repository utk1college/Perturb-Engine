param([ValidateSet('Data','Freeze','Pilot','RecoverPilot','Tune','Seal','Final','Report','Package','Demo')][string]$Stage,
      [ValidateSet('qwen','llama')][string]$Model = 'qwen',
      [ValidatePattern('^phase2_artifacts(?:_[a-zA-Z0-9-]+)?$')][string]$Work = 'phase2_artifacts')
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = 'D:\phase2-redo-lab'
if (-not (Test-Path -LiteralPath "$root\owned-workspace.json")) { throw 'Missing workspace ownership marker.' }
Set-Location -LiteralPath "$root\repo"
$env:HF_HOME = "$root\hf-cache"
$env:HF_HUB_CACHE = "$root\hf-cache\hub"
$env:HUGGINGFACE_HUB_CACHE = $env:HF_HUB_CACHE
# Process-only: do not change the lab account's persistent environment.
Remove-Item Env:TRANSFORMERS_CACHE -ErrorAction SilentlyContinue
$env:HF_DATASETS_CACHE = "$root\hf-cache\datasets"
$env:NLTK_DATA = "$root\nltk-data"
$env:PYTHONUTF8 = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:OMP_NUM_THREADS = '18'
$env:MKL_NUM_THREADS = '18'
$env:CUDA_VISIBLE_DEVICES = '0'
$python = "$root\.venv\Scripts\python.exe"
function Invoke-Phase { param([string[]]$Arguments)
    & $python -u -m phase2 --work $Work @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Phase 2 failed ($LASTEXITCODE): $Arguments" }
}
switch ($Stage) {
    'Data' {
        $config = if ($Work -eq 'phase2_artifacts_v2') { 'phase2/config.repair.json' } else { 'phase2/config.json' }
        Invoke-Phase @('prepare', '--config', $config)
        Invoke-Phase @('build')
    }
    'Freeze' { Invoke-Phase @('freeze') }
    'Pilot' { Invoke-Phase @('pilot', '--model', $Model) }
    'RecoverPilot' { Invoke-Phase @('recover-pilot', '--model', $Model) }
    'Tune' { Invoke-Phase @('tune', '--model', $Model) }
    'Seal' { Invoke-Phase @('seal-final') }
    'Final' { Invoke-Phase @('final', '--generation') }
    'Report' { Invoke-Phase @('report') }
    'Package' { Invoke-Phase @('package'); Invoke-Phase @('verify-bundles') }
    'Demo' { Invoke-Phase @('demo', '--model', $Model) }
}
