"""Write a *previous-slot* prediction CSV (vm_id,target_time_slot,predicted_cpu_mips).

Only a format sample / pipeline smoke test for the `load-ml` policy: C's real model replaces it.
Usage: python tools/baseline_predictions.py <scenario folder> <output csv>
"""
import csv
import sys
from pathlib import Path

folder, out = Path(sys.argv[1]), Path(sys.argv[2])
with (folder / "vms.csv").open(encoding="utf-8") as f:
    vms = list(csv.DictReader(f))
with (folder / "workload.csv").open(encoding="utf-8") as f:
    actual = {(r["vm_id"], int(r["time_slot"])): float(r["actual_cpu_mips"]) for r in csv.DictReader(f)}

out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["vm_id", "target_time_slot", "predicted_cpu_mips"])
    for v in vms:
        for t in range(int(v["start_slot"]), int(v["end_slot"])):
            w.writerow([v["vm_id"], t, actual[(v["vm_id"], t - 1)]])  # uses slot t-1 only
