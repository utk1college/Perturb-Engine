param(
    [Parameter(Mandatory=$true)][ValidateSet('Preflight','Diagnose','DataQualification','ReviewQualification','Qualify','DataMain','ReviewMain','Pilot','Tune','Seal','Final','Report','Package','Training','Demo')][string]$Stage,
    [ValidateSet('qwen','llama')][string]$Model = 'qwen',
    [ValidatePattern('^phase2_artifacts_v3(?:_[a-zA-Z0-9-]+)?$')][string]$Work = 'phase2_artifacts_v3_recovery2',
    [string]$Responses
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$taskRoot = 'D:\phase2-redo-lab'
if (-not (Test-Path -LiteralPath "$taskRoot\owned-workspace.json")) { throw 'Missing owned workspace marker.' }
Set-Location -LiteralPath "$taskRoot\repo"
$env:HF_HOME = "$taskRoot\hf-cache"
$env:HF_HUB_CACHE = "$taskRoot\hf-cache\hub"
$env:HUGGINGFACE_HUB_CACHE = $env:HF_HUB_CACHE
$env:HF_DATASETS_CACHE = "$taskRoot\hf-cache\datasets"
$env:NLTK_DATA = "$taskRoot\nltk-data"
$env:PIP_CACHE_DIR = "$taskRoot\pip-cache"
$env:PYTHONUTF8 = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:OMP_NUM_THREADS = '18'
$env:MKL_NUM_THREADS = '18'
$env:CUDA_VISIBLE_DEVICES = '0'
Remove-Item Env:TRANSFORMERS_CACHE -ErrorAction SilentlyContinue
$taskPython = "$taskRoot\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $taskPython)) { throw 'Existing lab Python venv missing. Use phase2\lab\Setup.ps1 first.' }
function Invoke-V3 { param([string[]]$Arguments)
    & $taskPython -u -m phase2_v3 --work $Work @Arguments
    if ($LASTEXITCODE -ne 0) { throw "V3 failed ($LASTEXITCODE): $Arguments. Keep artifacts and inspect the log." }
}
switch ($Stage) {
    'Diagnose' { Invoke-V3 @('diagnose-generation') }
    'Preflight' {
        & $taskPython -m pip check
        if ($LASTEXITCODE -ne 0) { throw 'Package compatibility check failed.' }
        & $taskPython -m unittest discover -s phase2_v3/tests -v
        if ($LASTEXITCODE -ne 0) { throw 'V3 CPU tests failed.' }
        Invoke-V3 @('preflight')
    }
    'DataQualification' {
        Invoke-V3 @('prepare', '--exclude-work', 'phase2_artifacts_v2', '--exclude-work', 'phase2_artifacts_v3')
        Invoke-V3 @('build', '--stage', 'qualification')
        Invoke-V3 @('export-review', '--stage', 'qualification')
        Get-Content -LiteralPath ".\$Work\data\qualification_candidate_audit.json" -Raw
    }
    'ReviewQualification' {
        if (-not $Responses) { throw 'Supply -Responses with the extracted reviewed response directory.' }
        Invoke-V3 @('import-review', '--stage', 'qualification', '--responses', $Responses)
        Invoke-V3 @('freeze', '--stage', 'qualification')
        Invoke-V3 @('qualify')
    }
    'Qualify' { Invoke-V3 @('qualify') }
    'DataMain' {
        Invoke-V3 @('build', '--stage', 'main')
        Invoke-V3 @('export-review', '--stage', 'main')
    }
    'ReviewMain' {
        if (-not $Responses) { throw 'Supply -Responses with the extracted reviewed response directory.' }
        Invoke-V3 @('import-review', '--stage', 'main', '--responses', $Responses)
        Invoke-V3 @('freeze', '--stage', 'main')
    }
    'Pilot' { Invoke-V3 @('pilot') }
    'Tune' { Invoke-V3 @('tune', '--model', $Model) }
    'Seal' { Invoke-V3 @('seal-final') }
    'Final' { Invoke-V3 @('final') }
    'Report' { Invoke-V3 @('report') }
    'Package' { Invoke-V3 @('package'); Invoke-V3 @('verify-bundles') }
    'Demo' { Invoke-V3 @('demo', '--model', $Model) }
    'Training' {
        Invoke-V3 @('pilot')
        $gate = Get-Content -LiteralPath ".\$Work\pilot_gate.json" -Raw | ConvertFrom-Json
        if (-not $gate.accepted) {
            Write-Host 'Pilot needs audit. Full training intentionally paused; share pilot_gate.json and selections\pilot-qwen.json.'
            break
        }
        Invoke-V3 @('tune', '--model', 'qwen')
        Invoke-V3 @('tune', '--model', 'llama')
        Invoke-V3 @('seal-final')
        Invoke-V3 @('final')
        Invoke-V3 @('report')
        Invoke-V3 @('package')
    }
}
