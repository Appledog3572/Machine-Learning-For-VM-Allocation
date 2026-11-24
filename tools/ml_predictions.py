"""Fit a one-step CPU trend model on separate scenarios and export simulator inputs."""

import argparse
import csv
from pathlib import Path
from statistics import linear_regression, mean


def read_csv(directory, name):
    with (directory / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_workload(directory):
    return {
        (row["vm_id"], int(row["time_slot"])): float(row["actual_cpu_mips"])
        for row in read_csv(directory, "workload.csv")
    }


def windows(directory, actual):
    for vm in read_csv(directory, "vms.csv"):
        vm_id = vm["vm_id"]
        capacity = int(vm["pes"]) * int(vm["mips_per_pe"])
        for slot in range(int(vm["start_slot"]), int(vm["end_slot"])):
            recent = [actual[vm_id, t] / capacity for t in range(slot - 3, slot)]
            slope = (recent[-1] - recent[0]) / 2
            yield vm_id, slot, capacity, recent[-1], slope


def train(directories):
    trends, changes = [], []
    for directory in directories:
        actual = read_workload(directory)
        for vm, slot, capacity, last, trend in windows(directory, actual):
            trends.append(trend)
            changes.append(actual[vm, slot] / capacity - last)
    if not trends:
        raise ValueError("training data has no VM execution slots")
    if min(trends) == max(trends):
        return 0.0, mean(changes)
    return linear_regression(trends, changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if args.scenario.resolve() in {path.resolve() for path in args.train}:
        parser.error("--train must use separate VM samples or scenario seeds")

    coefficient, intercept = train(args.train)
    predictions = []
    for vm, slot, capacity, last, trend in windows(args.scenario, read_workload(args.scenario)):
        utilization = max(0, min(1, last + intercept + coefficient * trend))
        predictions.append((vm, slot, round(capacity * utilization, 3)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["vm_id", "target_time_slot", "predicted_cpu_mips"])
        writer.writerows(predictions)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
