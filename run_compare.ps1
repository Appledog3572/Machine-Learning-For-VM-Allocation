# Run every test case x placement policy through A's CloudSim Plus simulator and collect the results.
#
# Usage (from the repo root, after setup.ps1 has succeeded once):
#   powershell -ExecutionPolicy Bypass -File .\run_compare.ps1                      # full comparison (ml_prediction\c_compare)
#   powershell -ExecutionPolicy Bypass -File .\run_compare.ps1 -Base ml_prediction\c_charts   # the three-chart workloads
# A load-ml method is skipped for a case whose cases.csv has no column for its prediction file.
#
# Reads  ml_prediction\c_compare\cases.csv  (written by make_team_comparison.py)
# Writes ml_prediction\c_compare\sim\<case>\<method>\   (placements.csv, host_slots.csv, summary.csv, replay.json ...)
#        ml_prediction\c_compare\sim_summary.csv        (all summary.csv rows with case + method columns)
#        ml_prediction\c_compare\sim_log.txt            (one line per run: ok / FAILED)

param([string]$Base = "ml_prediction\c_compare")
$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
$baseAbs = Join-Path $root $Base   # PowerShell names are case-insensitive, so not $base
$cases = Import-Csv (Join-Path $baseAbs "cases.csv") -Encoding UTF8
$log = Join-Path $baseAbs "sim_log.txt"
"" | Set-Content $log -Encoding UTF8

$methods = @(
    @{ name = "first-fit";       policy = "first-fit"; pred = $null },
    @{ name = "best-fit";        policy = "best-fit";  pred = $null },
    @{ name = "load-prev";       policy = "load-prev"; pred = $null },
    @{ name = "ml-multiscale";   policy = "load-ml";   pred = "multiscale" },
    @{ name = "ml-ours-delta";   policy = "load-ml";   pred = "ours_delta" },
    @{ name = "ml-ours-level";   policy = "load-ml";   pred = "ours_level" },
    @{ name = "load-ml";         policy = "load-ml";   pred = "ours" },
    @{ name = "ml-rf-split";     policy = "load-ml";   pred = "rf_split" },
    @{ name = "ml-rf-universal"; policy = "load-ml";   pred = "rf_universal" },
    @{ name = "ml-rf-universal-bal"; policy = "load-ml"; pred = "rf_universal_bal" },
    @{ name = "ml-univ";         policy = "load-ml";   pred = "univ_ml" },
    @{ name = "ml-univ-select";  policy = "load-ml";   pred = "univ_select" }
)

$cols = $cases[0].PSObject.Properties.Name
$methods = @($methods | Where-Object { -not $_.pred -or ($cols -contains $_.pred) })
$total = $cases.Count * $methods.Count
$i = 0
$rows = @()
$start = Get-Date
foreach ($c in $cases) {
    foreach ($m in $methods) {
        $i++
        $outRel = "$Base\sim\$($c.case)\$($m.name)"
        Write-Host ("[{0}/{1}] {2} / {3}" -f $i, $total, $c.case, $m.name)
        $runArgs = @{ Data = $c.data; Policy = $m.policy; Out = $outRel; Replay = "replay.json" }
        if ($m.pred) { $runArgs.Predictions = $c.($m.pred) }
        # run.ps1 treats Java's stderr WARNING lines as errors under "Stop", even when the run succeeds.
        # So: clear old output first, ignore that exception, and judge success by whether summary.csv appears.
        $outAbs = Join-Path $root $outRel
        if (Test-Path $outAbs) { Remove-Item $outAbs -Recurse -Force }
        $err = ""
        try { & (Join-Path $root "run.ps1") @runArgs 2>&1 | Out-Null } catch { $err = $_.Exception.Message }
        $summary = Join-Path $outAbs "summary.csv"
        if (Test-Path $summary) {
            foreach ($r in (Import-Csv $summary)) {
                $r | Add-Member -NotePropertyName case -NotePropertyValue $c.case -Force
                $r | Add-Member -NotePropertyName method -NotePropertyValue $m.name -Force
                $rows += $r
            }
            "ok      $($c.case) $($m.name)" | Add-Content $log -Encoding UTF8
        } else {
            "FAILED  $($c.case) $($m.name) $err" | Add-Content $log -Encoding UTF8
        }
    }
}
$rows | Export-Csv (Join-Path $baseAbs "sim_summary.csv") -NoTypeInformation -Encoding UTF8
$failed = (Select-String -Path $log -Pattern "^FAILED").Count
$mins = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
Write-Host ""
Write-Host "Done: $total runs in $mins min, $failed failed. Results: $Base\sim_summary.csv"
