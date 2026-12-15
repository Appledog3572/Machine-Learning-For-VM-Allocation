# Tests the CloudSim migration copy of the simulator (sim_migration) on this computer.
#
# Usage (from the repo root, after setup.ps1 has succeeded once):
#   powershell -ExecutionPolicy Bypass -File .\sim_migration\test_migration.ps1            # everything (about 3-5 min)
#   powershell -ExecutionPolicy Bypass -File .\sim_migration\test_migration.ps1 -Quick     # test1 only, 4 regression cases
#
# Steps
#   1. Copy the jars Maven uses for CloudSim Plus into sim_migration\target\dependency (java -cp needs them).
#   2. mvn test in sim_migration: the original SimulatorTest plus MigrationTest.
#   3. Regression: the original sim\ and sim_migration without --migrate, on every case of
#      ml_prediction\c_compare\cases.csv x every policy; every output file must be byte-identical.
#   4. CloudSim with migration on 480 test scenarios x 4 methods (sim_migration\testdata\jobs.csv), compared
#      with the CloudSim-free logic loop and with the Python results (testdata\python_reference.csv, python_moves.csv).
# Results: sim_migration\test_out\  (summary_<date>_<time>.txt, report_cloudsim.txt, results_cloudsim.csv, moves_cloudsim.csv, logs)

param([switch]$Quick, [switch]$SkipRegression)
$ErrorActionPreference = "Continue"
$here = $PSScriptRoot
$root = Split-Path $here -Parent
$mvn = Join-Path $root ".tools\apache-maven-3.9.9\bin\mvn.cmd"
if (-not (Test-Path $mvn)) { $mvn = "mvn" }
$out = Join-Path $here "test_out"
New-Item -ItemType Directory -Force $out | Out-Null
# A new summary file per run (an earlier summary can be locked, e.g. while another program has it open).
$summary = Join-Path $out ("summary_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".txt")
$lines = New-Object System.Collections.Generic.List[string]
function Note([string]$s) {
    Write-Host $s
    $lines.Add($s)
    try { Set-Content -Path $summary -Value $lines -Encoding UTF8 -ErrorAction Stop } catch { Write-Host "   (could not write $summary)" }
}
$start = Get-Date
Note ("sim_migration test " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss") + $(if ($Quick) { " (quick)" } else { "" }))
Note ("java: " + (& cmd /c "java -version 2>&1" | Select-Object -First 1))

# ---------------------------------------------------------------- 1. dependencies
Push-Location $here
& $mvn -q dependency:copy-dependencies "-DincludeScope=runtime" "-DoutputDirectory=target\dependency" *> (Join-Path $out "step1_dependencies.log")
$rc1 = $LASTEXITCODE
$jars = @(Get-ChildItem (Join-Path $here "target\dependency") -Filter *.jar -ErrorAction SilentlyContinue)
if ($rc1 -eq 0 -and $jars.Count -gt 0) { Note "1. dependencies: ok ($($jars.Count) jars in sim_migration\target\dependency)" }
else { Note "1. dependencies: FAILED (exit $rc1, see test_out\step1_dependencies.log)" }

# ---------------------------------------------------------------- 2. unit tests
$sr = Join-Path $here "target\surefire-reports"
if (Test-Path $sr) { Remove-Item $sr -Recurse -Force }
& $mvn -q test *> (Join-Path $out "step2_unit_tests.log")
$rc2 = $LASTEXITCODE
$nt = 0; $nf = 0; $ne = 0
foreach ($x in @(Get-ChildItem $sr -Filter "TEST-*.xml" -ErrorAction SilentlyContinue)) {
    [xml]$doc = Get-Content $x.FullName -Encoding UTF8
    $nt += [int]$doc.testsuite.tests; $nf += [int]$doc.testsuite.failures; $ne += [int]$doc.testsuite.errors
}
Note ("2. unit tests: " + $(if ($rc2 -eq 0) { "ok" } else { "FAILED" }) + " ($nt tests, $nf failures, $ne errors; test_out\step2_unit_tests.log)")
Pop-Location

$cpNew = (Join-Path $here "target\classes") + ";" + (Join-Path $here "target\dependency\*")
$cpOld = (Join-Path $root "sim\target\classes") + ";" + (Join-Path $here "target\dependency\*")

# ---------------------------------------------------------------- 3. regression without --migrate
if ($SkipRegression) {
    Note "3. regression: skipped"
} else {
    Push-Location (Join-Path $root "sim")
    & $mvn -q compile *> (Join-Path $out "step3_compile_original_sim.log")
    Pop-Location
    $cases = @(Import-Csv (Join-Path $root "ml_prediction\c_compare\cases.csv") -Encoding UTF8)
    if ($Quick) { $cases = @($cases | Select-Object -First 4) }
    $predCols = @($cases[0].PSObject.Properties.Name | Where-Object { $_ -ne "case" -and $_ -ne "data" })
    $reg = Join-Path $out "regress"
    if (Test-Path $reg) { Remove-Item $reg -Recurse -Force }
    $runs = 0; $same = 0; $bad = @()
    foreach ($c in $cases) {
        $methods = @(@("first-fit", ""), @("best-fit", ""), @("load-prev", ""))
        foreach ($p in $predCols) { if ($c.$p) { $methods += , @("load-ml", $p) } }
        foreach ($m in $methods) {
            $name = if ($m[1]) { "load-ml_" + $m[1] } else { $m[0] }
            $jargs = @("--data", (Join-Path $root $c.data), "--policy", $m[0], "--replay", "replay.json")
            if ($m[1]) { $jargs += @("--predictions", (Join-Path $root $c.($m[1]))) }
            $dirs = @{}
            foreach ($side in @("old", "new")) {
                $d = Join-Path $reg "$side\$($c.case)\$name"
                New-Item -ItemType Directory -Force (Split-Path $d -Parent) | Out-Null
                $cp = if ($side -eq "old") { $cpOld } else { $cpNew }
                & java -cp $cp vmalloc.Main @jargs --out $d *> "$d.log"
                $dirs[$side] = $d
            }
            $runs++
            $f1 = @(Get-ChildItem $dirs["old"] -File -ErrorAction SilentlyContinue | Sort-Object Name)
            $f2 = @(Get-ChildItem $dirs["new"] -File -ErrorAction SilentlyContinue | Sort-Object Name)
            $ok = ($f1.Count -gt 0) -and ($f1.Count -eq $f2.Count)
            if ($ok) {
                for ($k = 0; $k -lt $f1.Count; $k++) {
                    if ($f1[$k].Name -ne $f2[$k].Name -or
                        (Get-FileHash $f1[$k].FullName).Hash -ne (Get-FileHash $f2[$k].FullName).Hash) { $ok = $false }
                }
            }
            if ($ok) { $same++ } else { $bad += "$($c.case)/$name" }
            Write-Host ("   regression {0}: {1}/{2} {3}" -f $runs, $c.case, $name, $(if ($ok) { "same" } else { "DIFFERENT" }))
        }
    }
    Note "3. regression (sim_migration without --migrate vs original sim): $same / $runs runs byte-identical (all output files)"
    foreach ($b in $bad) { Note "   different: $b (test_out\regress\old|new\...)" }
}

# ---------------------------------------------------------------- 4. CloudSim with migration vs logic loop vs Python
Push-Location $here
$bargs = @("--jobs", "testdata\jobs.csv", "--reference", "testdata\python_reference.csv",
           "--reference-moves", "testdata\python_moves.csv", "--clf-model", "models\host_rf.txt.gz",
           "--engine", "cloudsim", "--out", "test_out")
if ($Quick) { $bargs += @("--only", "test1/") }
Write-Host "4. CloudSim migration runs (progress every 250 jobs; full log: test_out\step4_batch.log)"
& java -cp $cpNew vmalloc.BatchMain @bargs 2>&1 | Tee-Object -FilePath (Join-Path $out "step4_batch.log") |
    Select-String -Pattern "jobs \(|^engine=|Exception|at vmalloc" | ForEach-Object { Write-Host ("   " + $_.Line) }
$rc4 = $LASTEXITCODE
Pop-Location
$rep = Join-Path $out "report_cloudsim.txt"
if (Test-Path $rep) {
    Note ("4. CloudSim migration runs: " + $(if ($rc4 -eq 0) { "ok" } else { "see report" }) + " (test_out\report_cloudsim.txt)")
    foreach ($l in (Get-Content $rep -Encoding UTF8 | Select-Object -First 5)) { Note "   $l" }
} else {
    Note "4. CloudSim migration runs: FAILED (exit $rc4, see test_out\step4_batch.log)"
}

Note ("done in " + [math]::Round(((Get-Date) - $start).TotalMinutes, 1) + " min; summary: " + $summary)
