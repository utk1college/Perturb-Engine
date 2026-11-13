param([Parameter(Mandatory=$true)][string]$BackupRoot,
      [ValidatePattern('^phase2_artifacts_v3(?:_[a-zA-Z0-9-]+)?$')][string]$Work = 'phase2_artifacts_v3_recovery2')
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$taskRoot = [IO.Path]::GetFullPath('D:\phase2-redo-lab').TrimEnd('\')
if ($taskRoot -ne 'D:\phase2-redo-lab') { throw 'Unexpected cleanup target.' }
$item = Get-Item -LiteralPath $taskRoot
if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Workspace root must not be a junction/symlink.' }
$marker = Get-Content -LiteralPath "$taskRoot\owned-workspace.json" -Raw | ConvertFrom-Json
if ($marker.root -ne $taskRoot -or $marker.purpose -ne 'Perturb-Engine Phase 2 redo') { throw 'Ownership marker mismatch.' }
$active = Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python(w)?\.exe$' -and $_.ExecutablePath -like "$taskRoot\*" }
if ($active) { throw 'A workspace Python process is running; do not delete its environment.' }
$taskWork = "$taskRoot\repo\$Work"
$receipt = Get-Content -LiteralPath "$taskWork\upload_receipt.json" -Raw | ConvertFrom-Json
$hashes = Get-Content -LiteralPath "$taskWork\bundles\checksums.json" -Raw | ConvertFrom-Json
foreach ($asset in $hashes.PSObject.Properties) {
    if ($receipt.verified_assets.($asset.Name) -ne $asset.Value -or
        (Get-FileHash -LiteralPath "$taskWork\verified\$($asset.Name)").Hash.ToLowerInvariant() -ne $asset.Value) { throw 'Remote artifact verification is missing or changed.' }
}
Set-Location -LiteralPath "$taskRoot\repo"
$changes = & git status --porcelain --untracked-files=no
if ($LASTEXITCODE -ne 0 -or $changes) { throw 'Tracked source changes remain.' }
$head = & git rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $head -ne $receipt.git_sha) { throw 'Receipt refers to a different source commit.' }
$backup = [IO.Path]::GetFullPath($BackupRoot).TrimEnd('\')
if ($backup -eq $taskRoot -or $backup.StartsWith($taskRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Backup must be outside the workspace.' }
if (Test-Path -LiteralPath $backup) { throw 'Use a NEW backup directory; existing paths are never overwritten.' }
New-Item -ItemType Directory -Path $backup | Out-Null
# Preserve the entire repository, including v1/v2 experiments and optimizer checkpoints.
Copy-Item -LiteralPath "$taskRoot\repo" -Destination $backup -Recurse -Force
Copy-Item -LiteralPath "$taskRoot\owned-workspace.json" -Destination $backup
foreach ($file in Get-ChildItem -LiteralPath "$taskRoot\repo" -File -Recurse -Force) {
    $relative = $file.FullName.Substring(("$taskRoot\repo").Length + 1)
    if ((Get-FileHash -LiteralPath $file.FullName).Hash -ne (Get-FileHash -LiteralPath "$backup\repo\$relative").Hash) { throw "Backup mismatch: $relative" }
}
Write-Host "Full repository, previous experiments and release assets verified in $backup."
Set-Location -LiteralPath 'D:\'
# Exact absolute, ownership-checked target; never shared/global cache paths.
Remove-Item -LiteralPath $taskRoot -Recurse -Force
Remove-Item Env:HF_HOME,Env:HF_HUB_CACHE,Env:HUGGINGFACE_HUB_CACHE,Env:HF_DATASETS_CACHE,Env:NLTK_DATA,Env:PIP_CACHE_DIR,Env:GH_TOKEN -ErrorAction SilentlyContinue
Write-Host "Temporary workspace, venv and owned cache removed. Recoverable from $backup and the GitHub release. Revoke the temporary GitHub token."
