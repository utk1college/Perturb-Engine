param([ValidateSet('qwen','llama')][string]$Model = 'qwen')
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = 'D:\phase2-redo-lab'
$repo = "$root\repo"
if (-not (Test-Path -LiteralPath "$root\owned-workspace.json")) { throw 'Missing workspace ownership marker.' }
Set-Location -LiteralPath $repo
$active = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
    $_.CommandLine -and $_.CommandLine -match '(?:-m\s+phase2\b|phase2[\\/]lab)'
})
if ($active.Count) { throw 'A Phase 2 process is active. Do not retry concurrently.' }
& "$root\.venv\Scripts\python.exe" -m unittest discover -s phase2/tests -v
if ($LASTEXITCODE -ne 0) { throw 'Tests failed; original pilot remains untouched.' }
$work = "$repo\phase2_artifacts_v2"
$pilot = "$work\runs\pilot-$Model"
$manifest = Get-Content -LiteralPath "$pilot\manifest.json" -Raw | ConvertFrom-Json
if ($manifest.status -ne 'failed') { throw 'Retry requires a failed pilot; stop here.' }
if (Test-Path -LiteralPath "$work\final_protocol.json") { throw 'Final protocol sealed; retry is not permitted.' }
# Copy known model downloads into owned storage. Leave shared caches untouched.
$name = if ($Model -eq 'qwen') { 'models--Qwen--Qwen2.5-7B-Instruct' } else { 'models--meta-llama--Llama-3.1-8B-Instruct' }
$hub = "$root\hf-cache\hub"
New-Item -ItemType Directory -Path $hub -Force | Out-Null
$destination = Join-Path $hub $name
if (-not (Test-Path -LiteralPath $destination)) {
    $sources = @($env:TRANSFORMERS_CACHE, $env:HF_HUB_CACHE, $env:HUGGINGFACE_HUB_CACHE, 'E:\HF_CACHE')
    foreach ($cache in $sources) {
        if (-not $cache) { continue }
        $source = Join-Path $cache $name
        if (Test-Path -LiteralPath $source) {
            Write-Host "Copying cached model to owned storage; leaving $source untouched."
            Copy-Item -LiteralPath $source -Destination $destination -Recurse
            break
        }
    }
}
$recovery = "$work\recovery\pilot-$Model-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')"
# Resolve and validate BOTH move targets before moving any data.
$prefix = [IO.Path]::GetFullPath($work).TrimEnd('\') + '\'
foreach ($target in @($pilot, $recovery)) {
    if (-not [IO.Path]::GetFullPath($target).StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Unsafe recovery path.'
    }
}
if (Test-Path -LiteralPath $recovery) { throw 'Recovery target already exists.' }
New-Item -ItemType Directory -Path $recovery | Out-Null
Move-Item -LiteralPath $pilot -Destination "$recovery\run"
$evaluation = "$work\evaluations\pilot-$Model.json"
if (Test-Path -LiteralPath $evaluation) {
    Move-Item -LiteralPath $evaluation -Destination "$recovery\evaluation.json"
}
Write-Host "Failed pilot preserved at $recovery. Frozen data has not changed."
& "$PSScriptRoot\Run.ps1" -Work phase2_artifacts_v2 -Stage Pilot -Model $Model
