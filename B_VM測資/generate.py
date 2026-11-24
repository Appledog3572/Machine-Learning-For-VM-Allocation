"""Generate the team's five-minute VM traces using only the standard library."""
import argparse
import csv
from itertools import product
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

STRESS_HOSTS = [(f"h{i:02}", 4, 1000, 16384) for i in range(1, 5)]
STRESS_ARRIVALS = (24, 27, 30, 33)
STRESS_VMS = [
    (f"vm{i + 1:02}", 12 + i, 56, 3, 1000, 6144) for i in range(3)
] + [
    (f"vm{i + 4:02}", slot, slot + 16, 1, 1000, 2048)
    for i, slot in enumerate(STRESS_ARRIVALS)
]
SWEEP_ARRIVALS = (24, 30, 36, 42)
SWEEP_VMS = [
    (vm, start, 60, cores, mips, ram)
    for vm, start, _, cores, mips, ram in STRESS_VMS[:3]
] + [
    (f"vm{i + 4:02}", slot, slot + 16, 1, 1000, 2048)
    for i, slot in enumerate(SWEEP_ARRIVALS)
]
PEAK_RANGES = {"low": (2460, 2510), "medium": (2635, 2685), "high": (2820, 2910)}
RISE_SLOTS = {"sudden": 0, "fast": 2, "slow": 4}
PEAK_OFFSETS = {"early": -1, "aligned": 0, "late": 1}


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


def stress_workload(scenario, seed):
    rng = random.Random(seed)
    # Target one of the first two arrivals while a second resident host has room.
    # Before the spike, load-prev fills residents in descending baseline order.
    spike_index = rng.randrange(2)
    spike_slot = STRESS_ARRIVALS[spike_index]
    ramp_slots = rng.choice((2, 3))
    peak = rng.randint(2700, 2900)
    pre_peak = rng.randint(2390, 2470)
    for index, (vm, start, end, _, _, _) in enumerate(STRESS_VMS):
        # Match VM demand and background noise across the paired scenarios.
        vm_rng = random.Random(f"stress/{seed}/{vm}")
        base = 2140 - index * 70 if index < 3 else vm_rng.randint(840, 860)
        for slot in range(start - 12, end):
            demand = base + vm_rng.randint(-10, 10)
            if index == spike_index:
                if spike_slot <= slot < spike_slot + 3:
                    demand = peak + vm_rng_peak_offset(seed, slot)
                elif scenario == "ramp" and spike_slot - ramp_slots <= slot < spike_slot:
                    progress = (slot - spike_slot + ramp_slots + 1) / ramp_slots
                    demand = round(base + (pre_peak - base) * progress)
            yield vm, slot, demand


def vm_rng_peak_offset(seed, slot):
    return random.Random(f"peak/{seed}/{slot}").randint(-10, 10)


def sweep_workload(seed, amplitude, rise, overlap):
    rng = random.Random(f"sweep/{seed}/{amplitude}/{rise}/{overlap}")
    target = rng.randrange(2)
    peak_start = SWEEP_ARRIVALS[target] + PEAK_OFFSETS[overlap]
    rise_slots = RISE_SLOTS[rise]
    peak = rng.randint(*PEAK_RANGES[amplitude])
    pre_peak = min(peak - 80, rng.randint(2390, 2470))
    for index, (vm, start, end, _, _, _) in enumerate(SWEEP_VMS):
        base = 2140 - index * 70 + rng.randint(-12, 12) if index < 3 else rng.randint(840, 860)
        for slot in range(start - 12, end):
            demand = base + rng.randint(-10, 10)
            if index == target:
                if peak_start <= slot < peak_start + 3:
                    demand = peak + rng.randint(-10, 10)
                elif peak_start - rise_slots <= slot < peak_start:
                    progress = (slot - peak_start + rise_slots + 1) / rise_slots
                    demand = round(base + (pre_peak - base) * progress)
            yield vm, slot, demand


def write_case(folder, hosts, vms, demand):
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "hosts.csv", "host_id,pes,mips_per_pe,ram_mib", hosts)
    write_csv(folder / "vms.csv", "vm_id,start_slot,end_slot,pes,mips_per_pe,ram_mib", vms)
    write_csv(folder / "workload.csv", "vm_id,time_slot,actual_cpu_mips", demand)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stress", action="store_true", help="generate the two placement stress scenarios")
    mode.add_argument("--stress-sweep", action="store_true", help="vary peak, rise and overlap")
    args = parser.parse_args()
    if args.stress_sweep:
        for seed, peak, rise, overlap in product(args.seeds, PEAK_RANGES, RISE_SLOTS, PEAK_OFFSETS):
            folder = args.output / "stress_sweep" / f"seed_{seed}" / f"{peak}_{rise}_{overlap}"
            write_case(folder, STRESS_HOSTS, SWEEP_VMS, sweep_workload(seed, peak, rise, overlap))
    elif args.stress:
        for seed in args.seeds:
            for scenario in ("ramp", "sudden"):
                folder = args.output / "stress" / scenario / f"seed_{seed}"
                write_case(folder, STRESS_HOSTS, STRESS_VMS, stress_workload(scenario, seed))
    else:
        write_case(args.output / "small", HOSTS, VMS, workload("small", 0))
        for seed in args.seeds:
            for scenario in ("steady", "periodic", "bursty"):
                write_case(args.output / scenario / f"seed_{seed}", HOSTS, VMS, workload(scenario, seed))
    print(args.output.resolve())
