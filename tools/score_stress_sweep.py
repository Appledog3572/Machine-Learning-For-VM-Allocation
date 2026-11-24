"""Count avoidable high-load arrivals in paired CloudSim Plus replays."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from ml_predictions import read_csv, read_workload


def replay(directory):
    with (directory / "replay.json").open(encoding="utf-8") as stream:
        return json.load(stream)


def score(case, results):
    vm_specs = {row["vm_id"]: row for row in read_csv(case, "vms.csv")}
    actual = read_workload(case)
    hosts = {
        row["host_id"]: int(row["pes"]) * int(row["mips_per_pe"])
        for row in read_csv(case, "hosts.csv")
    }
    baseline = replay(results / "prev")
    model = replay(results / "multiscale")
    if baseline["policy"] != "load-prev" or model["policy"] != "load-ml":
        raise ValueError(f"{case}: unexpected replay policies")
    if baseline["threshold"] != 0.85 or model["threshold"] != baseline["threshold"]:
        raise ValueError(f"{case}: both policies must use the 85% threshold")
    for row in vm_specs.values():
        vm = row["vm_id"]
        start, end = int(row["start_slot"]), int(row["end_slot"])
        if sorted(t for key, t in actual if key == vm) != list(range(start - 12, end)):
            raise ValueError(f"{case}: incomplete or non-contiguous timeline for {vm}")
    if baseline["summary"]["vms"] != len(vm_specs) or model["summary"]["vms"] != len(vm_specs):
        raise ValueError(f"{case}: replay VM count does not match the input")
    placements = {row["vmId"]: row for row in model["placements"]}
    counts = Counter()
    for policy, data in (("prev", baseline), ("ml", model)):
        for name in ("highLoadSlots", "hostSlots", "rejected"):
            counts[f"{policy}_{name}"] = data["summary"][name]
    counts["cases_with_new_high_load"] = int(
        counts["prev_highLoadSlots"] == 0 and counts["ml_highLoadSlots"] > 0
    )

    for decision in baseline["placements"]:
        vm, slot = decision["vmId"], decision["slot"]
        # The sweep has one arrival at each slot and at least 6 slots between
        # the 1-vCPU arrivals. Four slots cover peaks that start one slot late.
        if int(vm_specs[vm]["pes"]) != 1:
            continue
        new = placements[vm]

        def exceeds(host, decisions):
            residents = [
                row["vmId"] for row in decisions
                if row["hostId"] == host and row["slot"] < slot
                and int(vm_specs[row["vmId"]]["end_slot"]) > slot
            ]
            return any(
                actual[vm, t] + sum(actual.get((key, t), 0) for key in residents) > 0.85 * hosts[host]
                for t in range(slot, slot + 4)
            )

        old_host, new_host = decision["hostId"], new["hostId"]
        old_hot = bool(old_host) and exceeds(old_host, baseline["placements"])
        new_hot = bool(new_host) and exceeds(new_host, model["placements"])
        if old_hot:
            counts["baseline_hot_arrivals"] += 1
            feasible = any(
                candidate["hostId"] != old_host and not exceeds(candidate["hostId"], baseline["placements"])
                for candidate in decision["candidates"]
            )
            if feasible:
                counts["avoidable"] += 1
                if new_host and not new_hot:
                    counts["avoided"] += 1
                    counts["avoided_by_switch"] += int(old_host != new_host)
        if new_hot and not old_hot:
            counts["new_hot_arrivals"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="generated stress_sweep directory")
    parser.add_argument("results", type=Path, help="replays grouped by seed, case and policy")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    total = Counter()
    groups = defaultdict(Counter)
    for seed in args.seeds:
        family = f"seed_{seed}"
        cases = sorted((args.data / family).iterdir())
        if len(cases) != 27:
            raise ValueError(f"{family}: expected 27 combinations")
        for case in cases:
            row = score(case, args.results / family / case.name)
            total.update(row)
            for value in case.name.split("_"):
                groups[value].update(row)
            if row["baseline_hot_arrivals"] or row["new_hot_arrivals"] or row["cases_with_new_high_load"]:
                print(f"{family}/{case.name} {dict(row)}")
    for group, row in sorted(groups.items()):
        print(f"{group}: {dict(row)}")
    print(f"total: {dict(total)}")


if __name__ == "__main__":
    main()
