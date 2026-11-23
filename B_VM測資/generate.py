"""Generate the team's five-minute VM traces using only the standard library."""
import argparse
import csv
import math
from pathlib import Path
import random


HOSTS = [(name, 4, 1000, 16384) for name in ("h01", "h02")]
# VM lifetime is [start, end). The preceding 12 slots are profiling history.
VMS = [
    ("vm01", 20, 50, 1, 1000, 2048),
    ("vm02", 22, 68, 2, 1000, 4096),
    ("vm03", 25, 60, 2, 1000, 4096),
    ("vm04", 33, 74, 1, 1000, 2048),
    ("vm05", 52, 90, 2, 1000, 4096),
]


def workload(scenario, seed):
    for index, (vm, start, end, cores, mips, _) in enumerate(VMS):
        rng = random.Random(f"{seed}/{scenario}/{vm}")
        base = rng.uniform(0.30, 0.65)
        phase = rng.uniform(0, math.tau)
        # Alternate quiet intervals and bursts of 2–5 consecutive slots.
        burst_start = start - 12 + rng.randint(3, 9)
        burst_end = burst_start + rng.randint(2, 5)
        for slot in range(start - 12, end):
            if scenario == "small":
                utilization = (3 + (index + slot // 4) % 6) / 10
            elif scenario == "steady":
                utilization = base + rng.uniform(-0.05, 0.05)
            elif scenario == "periodic":
                utilization = 0.55 + 0.38 * math.sin(math.tau * slot / 12 + phase)
                utilization += rng.uniform(-0.02, 0.02)
            else:
                if slot == burst_end:
                    burst_start = slot + rng.randint(4, 10)
                    burst_end = burst_start + rng.randint(2, 5)
                if burst_start <= slot < burst_end:
                    utilization = rng.uniform(0.85, 1.0)
                else:
                    utilization = rng.uniform(0.25, 0.50)
            yield vm, slot, round(utilization * cores * mips)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def write_case(folder, scenario, seed):
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "hosts.csv", "host_id,pes,mips_per_pe,ram_mib", HOSTS)
    write_csv(folder / "vms.csv", "vm_id,start_slot,end_slot,pes,mips_per_pe,ram_mib", VMS)
    write_csv(folder / "workload.csv", "vm_id,time_slot,actual_cpu_mips", workload(scenario, seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    write_case(args.output / "small", "small", 0)
    for seed in args.seeds:
        for scenario in ("steady", "periodic", "bursty"):
            write_case(args.output / scenario / f"seed_{seed}", scenario, seed)
    print(args.output.resolve())
