param([switch]$Worker,
      [ValidatePattern('^phase2_artifacts(?:_[a-zA-Z0-9-]+)?$')][string]$Work = 'phase2_artifacts')
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = 'D:\phase2-redo-lab'
$repo = "$root\repo"
if (-not (Test-Path -LiteralPath "$root\owned-workspace.json")) { throw 'Missing workspace marker.' }
Set-Location -LiteralPath $repo
$logs = "$repo\$Work\overnight"
New-Item -ItemType Directory -Path $logs -Force | Out-Null
$statusFile = "$logs\status.json"
if (-not $Worker) {
    if (Test-Path -LiteralPath $statusFile) {
        $old = Get-Content -LiteralPath $statusFile -Raw | ConvertFrom-Json
        if ($old.status -in @('running','launching') -and (Get-Process -Id $old.pid -ErrorAction SilentlyContinue)) {
            throw 'An overnight job is already running. Check its log before launching another.'
        }
    }
    $active = Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match 'phase2' -and $_.ExecutablePath -eq "$root\.venv\Scripts\python.exe"
    }
    if ($active) { throw 'A Phase 2 Python job is still running. Stop the old Data command with Ctrl+C first.' }
    $process = Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File', "$repo\phase2\lab\OvernightData.ps1", '-Worker', '-Work', $Work) -WindowStyle Hidden -PassThru -RedirectStandardOutput "$logs\output.log" -RedirectStandardError "$logs\error.log"
    Write-Host "Overnight Data launched: PID $($process.Id). You may disconnect remote desktop; keep the lab machine powered on."
    Write-Host "Status: $statusFile"
    Write-Host "Log: $logs\output.log"
    exit 0
}
Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class Phase2Awake {
    [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);
}
'@
function Save-Status { param([string]$State, [string]$Message)
    @{status=$State; pid=$PID; updated=(Get-Date).ToUniversalTime().ToString('o'); message=$Message} |
        ConvertTo-Json | Set-Content -LiteralPath $statusFile -Encoding UTF8
}
try {
    if ([Phase2Awake]::SetThreadExecutionState([uint32]2147483649) -eq 0) { throw 'Could not enable temporary sleep prevention.' }
    Save-Status 'running' 'Source preparation and perturbation generation'
    & "$repo\phase2\lab\Run.ps1" -Stage Data -Work $Work
    Save-Status 'ready_for_review' 'Data stage complete. Review review.csv before Freeze/training.'
}
catch {
    Save-Status 'failed' $_.Exception.Message
    Write-Error $_
    exit 1
}
finally {
    [Phase2Awake]::SetThreadExecutionState([uint32]2147483648) | Out-Null
}
