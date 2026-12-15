@echo off
rem Double-click to run the sim_migration tests (same as test_migration.ps1). Results: sim_migration\test_out\
cd /d "%~dp0.."
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0test_migration.ps1" %*
echo.
echo Finished. Results: sim_migration\test_out\ (summary_*.txt, report_cloudsim.txt)
pause
