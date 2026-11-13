param(
    [ValidateSet('DataQualification','DataMain','Pilot','Training')][string]$Stage = 'DataQualification',
    [ValidatePattern('^phase2_artifacts_v3(?:_[a-zA-Z0-9-]+)?$')][string]$Work = 'phase2_artifacts_v3_recovery2',
    [switch]$Worker
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$taskRoot = 'D:\phase2-redo-lab'
$taskRepo = "$taskRoot\repo"
if (-not (Test-Path -LiteralPath "$taskRoot\owned-workspace.json")) { throw 'Missing owned workspace marker.' }
Set-Location -LiteralPath $taskRepo
$taskLogs = "$taskRepo\$Work\overnight"
New-Item -ItemType Directory -Path $taskLogs -Force | Out-Null
$taskStatus = "$taskLogs\status.json"
if (-not $Worker) {
    $active = Get-CimInstance Win32_Process | Where-Object {
        ($_.Name -match '^python(w)?\.exe$' -and $_.ExecutablePath -eq "$taskRoot\.venv\Scripts\python.exe" -and $_.CommandLine -match 'phase2') -or
        ($_.Name -eq 'powershell.exe' -and $_.CommandLine -like '*phase2_v3\lab\Overnight.ps1*' -and $_.CommandLine -match '-Worker')
    }
    if ($active) { throw 'A lab Phase 2 job is already running; inspect it before launching another.' }
    $process = Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',"$taskRepo\phase2_v3\lab\Overnight.ps1",'-Worker','-Stage',$Stage,'-Work',$Work) -WindowStyle Hidden -PassThru -RedirectStandardOutput "$taskLogs\output.log" -RedirectStandardError "$taskLogs\error.log"
    Write-Host "V3 $Stage launched: PID $($process.Id). Disconnect remote desktop if needed; keep the machine powered on and the Windows user logged in."
    Write-Host "Status: $taskStatus"
    Write-Host "Log: $taskLogs\output.log"
    exit 0
}
Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class V3Awake {
    [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);
}
'@
function Save-V3Status { param([string]$State, [string]$Message)
    $payload = @{status=$State; stage=$Stage; pid=$PID; updated=(Get-Date).ToUniversalTime().ToString('o'); message=$Message}
    $payload | ConvertTo-Json | Set-Content -LiteralPath "$taskStatus.tmp" -Encoding UTF8
    Move-Item -LiteralPath "$taskStatus.tmp" -Destination $taskStatus -Force
}
try {
    if ([V3Awake]::SetThreadExecutionState([uint32]2147483649) -eq 0) { throw 'Temporary sleep prevention failed.' }
    Save-V3Status 'running' $Stage
    & "$taskRepo\phase2_v3\lab\Run.ps1" -Stage $Stage -Work $Work
    if ($Stage -in @('DataQualification','DataMain')) {
        Save-V3Status 'ready_for_review' 'Generation finished. Send the review ZIP to Codex before importing/freezing.'
    } elseif (Test-Path -LiteralPath "$taskRepo\$Work\pilot_gate.json") {
        $gate = Get-Content -LiteralPath "$taskRepo\$Work\pilot_gate.json" -Raw | ConvertFrom-Json
        if (-not $gate.accepted) { Save-V3Status 'needs_audit' $gate.message }
        else { Save-V3Status 'complete' "Finished $Stage. Inspect the generated reports." }
    } else { Save-V3Status 'complete' "Finished $Stage." }
}
catch {
    Save-V3Status 'failed' $_.Exception.Message
    Write-Error $_
    exit 1
}
finally { [V3Awake]::SetThreadExecutionState([uint32]2147483648) | Out-Null }
