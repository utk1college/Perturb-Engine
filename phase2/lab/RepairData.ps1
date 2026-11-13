param()
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = 'D:\phase2-redo-lab'
if (-not (Test-Path -LiteralPath "$root\owned-workspace.json")) { throw 'Missing workspace ownership marker.' }
Set-Location -LiteralPath "$root\repo"
$active = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match 'phase2' -and $_.ExecutablePath -eq "$root\.venv\Scripts\python.exe"
}
if ($active) { throw 'A Phase 2 job is running. Wait for it to stop before repair.' }
$python = "$root\.venv\Scripts\python.exe"
$env:HF_HOME = "$root\hf-cache"
$env:HF_DATASETS_CACHE = "$root\hf-cache\datasets"
$env:NLTK_DATA = "$root\nltk-data"
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '18'
$env:MKL_NUM_THREADS = '18'
$env:CUDA_VISIBLE_DEVICES = '0'
& $python -m unittest discover -s phase2/tests -v
if ($LASTEXITCODE -ne 0) { throw 'Tests failed; repair not launched.' }
& $python -u -m phase2 --work phase2_artifacts_v2 fork-data --from-work phase2_artifacts
if ($LASTEXITCODE -ne 0) { throw 'Protocol fork failed; repair not launched.' }
& .\phase2\lab\OvernightData.ps1 -Work phase2_artifacts_v2
