# Usage:
#   .\run.ps1 -Data B_VM測資\data\azure_v2_5vm -Policy first-fit [-Predictions pred.csv] [-Out out\x]
#   .\run.ps1 -Goal test            # run unit tests instead
param(
    [string]$Data, [string]$Policy, [string]$Predictions, [string]$Out, [string]$Replay, [string]$Goal
)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$mvn = "$root\.tools\apache-maven-3.9.9\bin\mvn.cmd"
if (-not (Test-Path $mvn)) { $mvn = "mvn" }
Push-Location "$root\sim"
try {
    if ($Goal) { & $mvn -q $Goal; exit $LASTEXITCODE }
    if (-not $Data -or -not $Policy) { throw "need -Data and -Policy (first-fit | best-fit | load-prev | load-ml)" }
    $dataAbs = (Resolve-Path (Join-Path $root $Data)).Path
    $a = "--data `"$dataAbs`" --policy $Policy"
    if ($Predictions) { $a += " --predictions `"$((Resolve-Path (Join-Path $root $Predictions)).Path)`"" }
    if ($Out) { $a += " --out `"$(Join-Path $root $Out)`"" }
    if ($Replay) { $a += " --replay `"$Replay`"" }   # default replay name carries policy + timestamp
    & $mvn -q compile exec:java "-Dexec.args=$a" 2>&1 | Select-String -Pattern "^policy=|ERROR|Exception"
} finally { Pop-Location }
