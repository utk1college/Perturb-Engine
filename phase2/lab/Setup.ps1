param([string]$TaskRoot = 'D:\phase2-redo-lab')
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
function Invoke-Checked { param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit $LASTEXITCODE" }
}
$root = [IO.Path]::GetFullPath($TaskRoot).TrimEnd('\')
if ($root -ne 'D:\phase2-redo-lab') { throw 'This runbook uses exactly D:\phase2-redo-lab.' }
if (-not (Test-Path -LiteralPath "$root\owned-workspace.json")) { throw 'Create the workspace marker with the bootstrap commands first.' }
$repo = "$root\repo"
Set-Location -LiteralPath $repo
$env:HF_HOME = "$root\hf-cache"
$env:HF_DATASETS_CACHE = "$root\hf-cache\datasets"
$env:NLTK_DATA = "$root\nltk-data"
$env:PIP_CACHE_DIR = "$root\pip-cache"
$env:PYTHONUTF8 = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:OMP_NUM_THREADS = '18'
$env:MKL_NUM_THREADS = '18'
$env:CUDA_VISIBLE_DEVICES = '0'
# Separate Hugging Face credentials/cache; never reuse global lab credentials.
$venv = "$root\.venv"
if (-not (Test-Path -LiteralPath "$venv\Scripts\python.exe")) {
    Invoke-Checked 'py' @('-3.11', '-m', 'venv', $venv)
}
$python = "$venv\Scripts\python.exe"
Invoke-Checked $python @('-m', 'pip', 'install', '--upgrade', 'pip==25.2')
Invoke-Checked $python @('-m', 'pip', 'install', 'torch==2.8.0', '--index-url', 'https://download.pytorch.org/whl/cu126')
Invoke-Checked $python @('-m', 'pip', 'install', '-r', 'phase2/requirements.txt')
Invoke-Checked $python @('-m', 'pip', 'install', 'https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl')
Invoke-Checked $python @('-m', 'pip', 'check')
Invoke-Checked $python @('-m', 'nltk.downloader', '-d', $env:NLTK_DATA, 'wordnet', 'omw-1.4', 'averaged_perceptron_tagger_eng')
Invoke-Checked $python @('-m', 'unittest', 'discover', '-s', 'phase2/tests', '-v')
Invoke-Checked $python @('-m', 'phase2', '--work', 'phase2_artifacts', 'preflight')
Write-Host 'Setup and CUDA/NF4 preflight passed. See phase2/LAB_RUNBOOK.md for dataset review and runs.'
