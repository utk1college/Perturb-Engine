param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Sources','Develop','Build','Review','Seal','Package')][string]$Stage,
    [string]$PythonExe = '',
    [string]$RunName = 'strong-20261029-v1',
    [string]$ReviewFile = '',
    [string]$DuplicateDecisions = ''
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if ($RunName -notmatch '^[a-zA-Z0-9][a-zA-Z0-9-]*$') { throw 'RunName must contain only letters, digits and hyphens.' }
if (-not $PythonExe) { $PythonExe = '.\.venv311\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonExe)) { throw 'Provide a Python environment with the generation dependencies.' }
function Invoke-Checked {
    param([string[]]$Arguments)
    & $PythonExe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Stage $Stage failed; inspect output. Existing files are preserved." }
}
$sourcePath = "scratch/$RunName-sources"
$buildPath = "scratch/$RunName-build"
$sealPath = "scratch/$RunName-sealed"
$releasePath = "scratch/$RunName-release"
switch ($Stage) {
    'Sources' {
        $arguments = @('-m', 'rule_benchmark.strong_sources', '--cached', 'scratch/rules-v2-sources-20261028', '--output', $sourcePath)
        foreach ($split in @('train','validation','test')) {
            $arguments += @('--exclude', "scratch/educational-combined-final-20261029/$split.jsonl")
        }
        Invoke-Checked -Arguments $arguments
    }
    { $_ -in 'Develop','Build' } {
        $targetPath = $buildPath
        if ($Stage -eq 'Develop') { $targetPath = "scratch/$RunName-development" }
        $arguments = @('-m', 'rule_benchmark.strong_build', '--source', $sourcePath, '--output', $targetPath)
        $config = Get-Content -LiteralPath 'rule_benchmark/build_config.json' -Raw | ConvertFrom-Json
        foreach ($historyPath in $config.history) {
            if (-not (Test-Path -LiteralPath $historyPath)) { throw "Missing historical exclusion file: $historyPath" }
            $arguments += @('--history', $historyPath)
        }
        if ($Stage -eq 'Develop') { $arguments += @('--development-only', '--limit', '30') }
        Invoke-Checked -Arguments $arguments
    }
    'Review' {
        Invoke-Checked -Arguments @('-m', 'rule_benchmark.prepare', 'export-review', '--build', $buildPath, '--output', "scratch/$RunName-review.csv")
    }
    'Seal' {
        if (-not $ReviewFile) { throw 'Supply the genuinely completed review CSV through -ReviewFile.' }
        $arguments = @('-m', 'rule_benchmark.prepare', 'seal', '--build', $buildPath, '--review', $ReviewFile, '--output', $sealPath)
        if ($DuplicateDecisions) { $arguments += @('--duplicate-decisions', $DuplicateDecisions) }
        Invoke-Checked -Arguments $arguments
    }
    'Package' {
        Invoke-Checked -Arguments @('-m', 'rule_benchmark.strong_release', '--sealed', $sealPath, '--output', $releasePath)
        Invoke-Checked -Arguments @('-m', 'rule_benchmark.lab_dataset', 'pack', '--data', $releasePath, '--archive', "scratch/$RunName-lab.zip", '--public', "data/$RunName")
    }
}
