param([string]$GitName, [string]$GitEmail, [string]$Tag = 'phase2-redo-v1',
      [ValidatePattern('^phase2_artifacts(?:_[a-zA-Z0-9-]+)?$')][string]$Work = 'phase2_artifacts')
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if (-not $GitName -or -not $GitEmail) { throw 'Supply -GitName and -GitEmail for repository-local attribution.' }
$root = 'D:\phase2-redo-lab'
Set-Location -LiteralPath "$root\repo"
function Git-Checked { param([string[]]$Arguments)
    & git @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Git failed: $Arguments" }
}
Git-Checked @('config', '--local', 'user.name', $GitName)
Git-Checked @('config', '--local', 'user.email', $GitEmail)
Git-Checked @('add', 'phase2')
$staged = & git diff --cached --name-only
if ($LASTEXITCODE -ne 0) { throw 'Git index check failed' }
if ($staged) { Git-Checked @('commit', '-m', 'Record lab protocol and Phase 2 execution support') }
$secure = Read-Host 'Temporary GitHub token (contents + releases write access)' -AsSecureString
$ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try { $env:GH_TOKEN = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr) }
finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
if (Test-Path Env:GIT_CONFIG_COUNT) { throw 'An existing Git environment override is present; use a fresh PowerShell session.' }
try {
    $env:GIT_CONFIG_COUNT = '1'
    $env:GIT_CONFIG_KEY_0 = 'http.https://github.com/.extraheader'
    $env:GIT_CONFIG_VALUE_0 = 'AUTHORIZATION: basic ' + [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes('x-access-token:' + $env:GH_TOKEN))
    Git-Checked @('-c', 'credential.helper=', 'push', '--set-upstream', 'origin', 'codex/phase2-redo')
    Remove-Item Env:GIT_CONFIG_COUNT,Env:GIT_CONFIG_KEY_0,Env:GIT_CONFIG_VALUE_0
    & "$root\.venv\Scripts\python.exe" -m phase2 --work $Work publish --tag $Tag
    if ($LASTEXITCODE -ne 0) { throw 'Release verification failed. Preserve the workspace and retry.' }
}
finally {
    Remove-Item Env:GH_TOKEN,Env:GIT_CONFIG_COUNT,Env:GIT_CONFIG_KEY_0,Env:GIT_CONFIG_VALUE_0 -ErrorAction SilentlyContinue
}
Write-Host 'Branch pushed; results and adapters uploaded and downloaded for checksum verification.'
