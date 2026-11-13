param(
    [ValidateSet('all','setup','baseline','tune','seal','train','evaluate','report')][string]$Stage = 'all',
    [ValidatePattern('^phase2_artifacts_v3(?:_[a-zA-Z0-9-]+)?$')][string]$Work = 'phase2_artifacts_v3_recovery2',
    [switch]$Worker,
    [string]$LogTag
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$taskRoot = 'D:\phase2-redo-lab'
$taskRepo = "$taskRoot\repo"
$taskPython = "$taskRoot\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath "$taskRoot\owned-workspace.json")) { throw 'Missing owned workspace marker.' }
if (-not (Test-Path -LiteralPath $taskPython)) { throw 'Existing lab Python venv missing.' }
Set-Location -LiteralPath $taskRepo
$taskLogs = "$taskRepo\$Work\before_after\overnight"
New-Item -ItemType Directory -Path $taskLogs -Force | Out-Null
$taskStatus = "$taskLogs\status.json"
if (-not $Worker) {
    $active = Get-CimInstance Win32_Process | Where-Object {
        ($_.Name -match '^python(w)?\.exe$' -and $_.ExecutablePath -eq $taskPython -and $_.CommandLine -match 'phase2') -or
        ($_.Name -eq 'powershell.exe' -and $_.CommandLine -match 'phase2_v3[\\/]lab[\\/](Overnight|BeforeAfter)\.ps1' -and $_.CommandLine -match '-Worker')
    }
    if ($active) { throw 'A Phase 2 job is already running; inspect it before launching another.' }
    $LogTag = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0,8)
    $process = Start-Process -FilePath 'powershell.exe' -ArgumentList @(
        '-NoProfile','-ExecutionPolicy','Bypass','-File',"$taskRepo\phase2_v3\lab\BeforeAfter.ps1",
        '-Worker','-Stage',$Stage,'-Work',$Work,'-LogTag',$LogTag
    ) -WindowStyle Hidden -PassThru -RedirectStandardOutput "$taskLogs\output-$LogTag.log" -RedirectStandardError "$taskLogs\error-$LogTag.log"
    Write-Host "Before/after $Stage launched: PID $($process.Id). Keep the machine powered on and the Windows user logged in."
    Write-Host "Status: $taskStatus"
    Write-Host "Output: $taskLogs\output-$LogTag.log"
    Write-Host "Errors/progress: $taskLogs\error-$LogTag.log"
    exit 0
}
if (-not $LogTag) { throw 'Worker requires the launcher log tag.' }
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
Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class BeforeAfterAwake {
    [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);
}
'@
function Save-ExperimentStatus { param([string]$State, [string]$Message)
    $payload = @{status=$State; stage=$Stage; pid=$PID; updated=(Get-Date).ToUniversalTime().ToString('o'); message=$Message;
        output_log="$taskLogs\output-$LogTag.log"; error_log="$taskLogs\error-$LogTag.log"}
    $payload | ConvertTo-Json | Set-Content -LiteralPath "$taskStatus.tmp" -Encoding UTF8
    Move-Item -LiteralPath "$taskStatus.tmp" -Destination $taskStatus -Force
}
try {
    if ([BeforeAfterAwake]::SetThreadExecutionState([uint32]2147483649) -eq 0) { throw 'Temporary sleep prevention failed.' }
    Save-ExperimentStatus 'running' "Before/after: $Stage"
    & $taskPython -u -m phase2_v3.lab.before_after --work $Work $Stage
    if ($LASTEXITCODE -ne 0) { throw "Before/after exited with code $LASTEXITCODE. Inspect the new logs; existing pilot and data remain preserved." }
    Save-ExperimentStatus 'complete' "Finished $Stage. Reports: $Work\before_after\reports\RESULTS.md"
}
catch {
    Save-ExperimentStatus 'failed' $_.Exception.Message
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
finally { [BeforeAfterAwake]::SetThreadExecutionState([uint32]2147483648) | Out-Null }
