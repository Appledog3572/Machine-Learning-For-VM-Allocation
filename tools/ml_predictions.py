"""Fit a one-step CPU trend model on separate scenarios and export simulator inputs."""

import argparse
import csv
from heapq import nsmallest
from math import dist
from pathlib import Path
from statistics import linear_regression, mean, pstdev


def read_csv(directory, name):
    with (directory / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_workload(directory):
    return {
        (row["vm_id"], int(row["time_slot"])): float(row["actual_cpu_mips"])
        for row in read_csv(directory, "workload.csv")
    }


def windows(directory, actual, history):
    for vm in read_csv(directory, "vms.csv"):
        vm_id = vm["vm_id"]
        capacity = int(vm["pes"]) * int(vm["mips_per_pe"])
        for slot in range(int(vm["start_slot"]), int(vm["end_slot"])):
            recent = [actual[vm_id, t] / capacity for t in range(slot - history, slot)]
            yield vm_id, slot, capacity, recent


def trend(values):
    return linear_regression(range(len(values)), values).slope


def train(directories, history):
    trends, changes = [], []
    for directory in directories:
        actual = read_workload(directory)
        for vm, slot, capacity, recent in windows(directory, actual, history):
            trends.append(trend(recent))
            changes.append(actual[vm, slot] / capacity - recent[-1])
    if not trends:
        raise ValueError("training data has no VM execution slots")
    if min(trends) == max(trends):
        return 0.0, mean(changes)
    return linear_regression(trends, changes)


def multiscale_features(recent):
    return recent[-1], trend(recent[-3:]), trend(recent), recent[-1] - mean(recent[:-3])


def fit_multiscale(directories):
    examples = []
    for directory in directories:
        actual = read_workload(directory)
        for vm, slot, capacity, recent in windows(directory, actual, 12):
            change = actual[vm, slot] / capacity - recent[-1]
            examples.append((multiscale_features(recent), change))
    if not examples:
        raise ValueError("training data has no VM execution slots")

    scales = [pstdev(column) or 1.0 for column in zip(*(features for features, _ in examples))]

    def scale(features):
        return tuple(value / spread for value, spread in zip(features, scales))

    training = [(scale(features), change) for features, change in examples]

    def predict_change(recent):
        query = scale(multiscale_features(recent))
        neighbors = nsmallest(3, training, key=lambda row: dist(query, row[0]))
        return mean(change for _, change in neighbors)

    return predict_change


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--history", type=int, choices=(3, 12), default=3)
    parser.add_argument("--model", choices=("trend", "multiscale"), default="trend")
    args = parser.parse_args()
    if args.scenario.resolve() in {path.resolve() for path in args.train}:
        parser.error("--train must use separate VM samples or scenario seeds")

    if args.model == "multiscale":
        history = 12
        predict_change = fit_multiscale(args.train)
    else:
        history = args.history
        coefficient, intercept = train(args.train, history)

        def predict_change(recent):
            return intercept + coefficient * trend(recent)

    predictions = []
    actual = read_workload(args.scenario)
    for vm, slot, capacity, recent in windows(args.scenario, actual, history):
        utilization = max(0, min(1, recent[-1] + predict_change(recent)))
        predictions.append((vm, slot, round(capacity * utilization, 3)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["vm_id", "target_time_slot", "predicted_cpu_mips"])
        writer.writerows(predictions)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
