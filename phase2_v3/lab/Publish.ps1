param([string]$Tag = 'phase2-consistency-v3',
      [ValidatePattern('^phase2_artifacts_v3(?:_[a-zA-Z0-9-]+)?$')][string]$Work = 'phase2_artifacts_v3_recovery2')
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$taskRoot = 'D:\phase2-redo-lab'
if (-not (Test-Path -LiteralPath "$taskRoot\owned-workspace.json")) { throw 'Missing workspace marker.' }
Set-Location -LiteralPath "$taskRoot\repo"
$branch = & git branch --show-current
if ($LASTEXITCODE -ne 0 -or $branch -ne 'codex/mixed-perturbation-recovery') { throw 'Expected mixed-perturbation recovery source branch.' }
$changes = & git status --porcelain --untracked-files=no
if ($LASTEXITCODE -ne 0 -or $changes) { throw 'Tracked source changes need to be committed before publishing.' }
if (Test-Path Env:GIT_CONFIG_COUNT) { throw 'An existing Git environment override is present; use a fresh terminal.' }
$secure = Read-Host 'Temporary GitHub token (repository contents write)' -AsSecureString
$ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try { $env:GH_TOKEN = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr) }
finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
try {
    $env:GIT_CONFIG_COUNT = '1'
    $env:GIT_CONFIG_KEY_0 = 'http.https://github.com/.extraheader'
    $env:GIT_CONFIG_VALUE_0 = 'AUTHORIZATION: basic ' + [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes('x-access-token:' + $env:GH_TOKEN))
    & git -c credential.helper= push origin HEAD:refs/heads/codex/mixed-perturbation-recovery
    if ($LASTEXITCODE -ne 0) { throw 'Source push failed. Keep the workspace.' }
    Remove-Item Env:GIT_CONFIG_COUNT,Env:GIT_CONFIG_KEY_0,Env:GIT_CONFIG_VALUE_0
    & "$taskRoot\.venv\Scripts\python.exe" -m phase2_v3 --work $Work publish --tag $Tag
    if ($LASTEXITCODE -ne 0) { throw 'Release verification failed. Keep the workspace and retry.' }
}
finally { Remove-Item Env:GH_TOKEN,Env:GIT_CONFIG_COUNT,Env:GIT_CONFIG_KEY_0,Env:GIT_CONFIG_VALUE_0 -ErrorAction SilentlyContinue }
Write-Host 'Source pushed and release assets downloaded for checksum verification. Token was not stored in Git credentials.'
