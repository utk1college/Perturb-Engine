param([string]$BackupRoot = 'E:\phase2-redo-backup',
      [ValidatePattern('^phase2_artifacts(?:_[a-zA-Z0-9-]+)?$')][string]$Work = 'phase2_artifacts')
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = [IO.Path]::GetFullPath('D:\phase2-redo-lab').TrimEnd('\')
if ($root -ne 'D:\phase2-redo-lab' -or -not (Test-Path -LiteralPath "$root\owned-workspace.json")) { throw 'Invalid owned workspace.' }
$marker = Get-Content -LiteralPath "$root\owned-workspace.json" -Raw | ConvertFrom-Json
if ($marker.root -ne $root -or $marker.purpose -ne 'Perturb-Engine Phase 2 redo') { throw 'Ownership marker mismatch.' }
$work = "$root\repo\$Work"
$receipt = Get-Content -LiteralPath "$work\upload_receipt.json" -Raw | ConvertFrom-Json
$hashes = Get-Content -LiteralPath "$work\bundles\checksums.json" -Raw | ConvertFrom-Json
foreach ($asset in $hashes.PSObject.Properties) {
    $verified = "$work\verified\$($asset.Name)"
    if ($receipt.verified_assets.($asset.Name) -ne $asset.Value) { throw 'Missing verified remote asset in receipt.' }
    if ((Get-FileHash -LiteralPath $verified -Algorithm SHA256).Hash.ToLowerInvariant() -ne $asset.Value) { throw 'Downloaded remote asset changed.' }
}
Set-Location -LiteralPath "$root\repo"
$changes = & git status --porcelain --untracked-files=no
if ($LASTEXITCODE -ne 0 -or $changes) { throw 'Tracked changes remain; commit/push them before cleanup.' }
$head = & git rev-parse HEAD
if ($head -ne $receipt.git_sha) { throw 'Upload receipt is for a different source commit.' }
$backup = [IO.Path]::GetFullPath($BackupRoot).TrimEnd('\')
if ($backup -eq $root -or $backup.StartsWith($root + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Backup must be outside the deleted workspace.' }
if (Test-Path -LiteralPath $backup) { throw 'Backup path already exists; choose a NEW directory, no overwrite.' }
New-Item -ItemType Directory -Path $backup | Out-Null
Copy-Item -LiteralPath "$work\bundles" -Destination $backup -Recurse
Copy-Item -LiteralPath "$work\upload_receipt.json" -Destination $backup
foreach ($asset in $hashes.PSObject.Properties) {
    if ((Get-FileHash -LiteralPath "$backup\bundles\$($asset.Name)" -Algorithm SHA256).Hash.ToLowerInvariant() -ne $asset.Value) { throw 'Second backup verification failed.' }
}
Write-Host "Verified remote assets and second backup: $backup"
Set-Location -LiteralPath 'D:\'
# Exact validated target only. Does not touch global caches/settings/credentials.
Remove-Item -LiteralPath $root -Recurse -Force
Remove-Item Env:HF_HOME,Env:HF_DATASETS_CACHE,Env:NLTK_DATA,Env:PIP_CACHE_DIR,Env:GH_TOKEN -ErrorAction SilentlyContinue
Write-Host "Temporary lab workspace removed. Adapters/results are recoverable from $backup and the GitHub release. Revoke your temporary GitHub token in GitHub settings."
