# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
# Run from PowerShell 7 after generating the study manifest.
param(
    [string]$Out = "build/fusion",
    [string]$RunnerRoot = "$env:USERPROFILE/actions-runner",
    [string]$Python = ".venv/Scripts/python.exe",
    [string]$Lineage,
    [switch]$TileStudy,
    [switch]$MinStudy,
    [string]$FactoryControl,
    [Alias("FactoryCandidate")][string]$BinaryDir,
    [string[]]$Operation,
    [ValidateSet("original", "small", "near", "large")]
    [string]$Size = "original"
)
$ErrorActionPreference = "Stop"
$standalone = $MinStudy -or $FactoryControl
if ($standalone -and ($TileStudy -or $Lineage)) { throw "Standalone studies run their own fixture matrix" }
if ($MinStudy -and $FactoryControl) { throw "Select one standalone study" }
if ($FactoryControl) { $FactoryControl = (Resolve-Path -LiteralPath $FactoryControl).Path }
if ($Operation -and -not $FactoryControl) { throw "-Operation requires -FactoryControl" }
if ($standalone) {
    if (-not $PSBoundParameters.ContainsKey("Out")) {
        $Out = if ($FactoryControl) { "build/reduction-factories" } else { "build/min-study" }
    }
    New-Item -ItemType Directory -Force -Path $Out | Out-Null
}
$outDir = (Resolve-Path -LiteralPath $Out).Path
if (-not $standalone) { $manifest = (Resolve-Path -LiteralPath (Join-Path $outDir "cases.jsonl")).Path }
$diagnostics = (Resolve-Path -LiteralPath (Join-Path $RunnerRoot "_diag")).Path
$interpreter = (Get-Command $Python).Source

function Get-WorkerLog {
    (Get-ChildItem -LiteralPath $diagnostics -Filter "Worker_*.log" |
        Sort-Object Name -Descending | Select-Object -First 1).Name
}

do {
    if (Get-Process -Name Runner.Worker -ErrorAction SilentlyContinue) {
        Write-Host "Waiting for the local CI job to finish."
        do { Start-Sleep -Seconds 2 } while (Get-Process -Name Runner.Worker -ErrorAction SilentlyContinue)
    }
    $previous = Get-WorkerLog
    $attempt = Join-Path $outDir ("attempts/" + [guid]::NewGuid())
    New-Item -ItemType Directory -Path $attempt -Force | Out-Null
    if (-not $standalone) { Copy-Item -LiteralPath $manifest -Destination $attempt }
    $info = [Diagnostics.ProcessStartInfo]::new($interpreter)
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $arguments = if ($FactoryControl) {
        @((Join-Path $PSScriptRoot "factory_study.py"), "--control", $FactoryControl, "--out", (Join-Path $attempt "factory.jsonl"))
    } elseif ($MinStudy) {
        @((Join-Path $PSScriptRoot "min_study.py"), "--out", (Join-Path $attempt "min.jsonl"))
    } elseif ($TileStudy) {
        @((Join-Path $PSScriptRoot "tile_study.py"), "--out", (Join-Path $attempt "tiles.jsonl"))
    } else {
        @((Join-Path $PSScriptRoot "study.py"), "evaluate", "--out", $attempt, "--size", $Size)
    }
    foreach ($arg in $arguments) {
        $info.ArgumentList.Add($arg)
    }
    if ($BinaryDir) {
        $option = if ($FactoryControl) { "--current" } else { "--binary-dir" }
        $info.ArgumentList.Add($option)
        $info.ArgumentList.Add((Resolve-Path -LiteralPath $BinaryDir).Path)
    }
    foreach ($op in $Operation) {
        $info.ArgumentList.Add("--operation")
        $info.ArgumentList.Add($op)
    }
    if ($Lineage) {
        $info.ArgumentList.Add("--lineage")
        $info.ArgumentList.Add($Lineage)
    }
    $start = [DateTime]::UtcNow
    $process = [Diagnostics.Process]::Start($info)
    $overlap = $false
    try {
        do {
            # A new worker log also detects jobs which finished between polls.
            if ((Get-Process -Name Runner.Worker -ErrorAction SilentlyContinue) -or ((Get-WorkerLog) -ne $previous)) {
                $overlap = $true
                if (-not $process.HasExited) { $process.Kill($true) }
                break
            }
        } while (-not $process.WaitForExit(1000))
        $process.WaitForExit()
        $last = Get-WorkerLog
        $overlap = $overlap -or ($last -ne $previous)
        $window = [ordered]@{
            started_utc = $start.ToString("o")
            ended_utc = [DateTime]::UtcNow.ToString("o")
            poll_ms = 1000
            worker_log_before = $previous
            worker_log_after = $last
            runner = $diagnostics
            overlap = $overlap
            exit_code = $process.ExitCode
        }
        $window | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $attempt "ci-window.json")
        if ($overlap) { Write-Host "CI started during measurement. Discarding $attempt and retrying." }
        if (-not $overlap -and $process.ExitCode -ne 0) { throw "Evaluation failed in $attempt" }
    } finally {
        if (-not $process.HasExited) { $process.Kill($true) }
        $process.Dispose()
    }
} while ($overlap)

if ($standalone) {
    $name = if ($FactoryControl) { "factory" } else { "min" }
    $lines = @(Get-Content -LiteralPath (Join-Path $attempt "$name.jsonl"))
    $metadata = $lines[0] | ConvertFrom-Json -AsHashtable
    $metadata["ci_window"] = $window
    $lines[0] = $metadata | ConvertTo-Json -Depth 12 -Compress
    $accepted = Join-Path $attempt "accepted.jsonl"
    $lines | Set-Content -LiteralPath $accepted -Encoding utf8NoBOM
    $result = Join-Path $outDir "$name-results.jsonl"
    [IO.File]::Move($accepted, $result, $true)
    if ($FactoryControl) {
        & $interpreter (Join-Path $PSScriptRoot "factory_study.py") --report --out $result
    } else {
        & $interpreter (Join-Path $PSScriptRoot "min_report.py") $result
    }
    exit $LASTEXITCODE
}
if ($TileStudy) {
    $lines = @(Get-Content -LiteralPath (Join-Path $attempt "tiles.jsonl"))
    $metadata = $lines[0] | ConvertFrom-Json -AsHashtable
    $metadata["ci_window"] = $window
    $lines[0] = $metadata | ConvertTo-Json -Depth 10 -Compress
    $accepted = Join-Path $attempt "accepted-tiles.jsonl"
    $lines | Set-Content -LiteralPath $accepted -Encoding utf8NoBOM
    [IO.File]::Move($accepted, (Join-Path (Split-Path $outDir) "fusion-tile-results.jsonl"), $true)
    return
}
$run = Get-ChildItem (Join-Path $attempt "runs") -Filter "*.jsonl"
if (@($run).Count -ne 1) { throw "Expected one completed run in $attempt" }
Copy-Item (Join-Path $attempt "ci-window.json") (Join-Path $outDir ($run.BaseName + "-ci-window.json"))
foreach ($dir in @("catalogs", "runs")) {
    $dest = Join-Path $outDir $dir
    New-Item -ItemType Directory -Path $dest -Force | Out-Null
    foreach ($file in Get-ChildItem (Join-Path $attempt $dir) -Filter "*.jsonl") {
        $path = Join-Path $dest $file.Name
        if (-not (Test-Path -LiteralPath $path)) { [IO.File]::Move($file.FullName, $path) }
    }
}
