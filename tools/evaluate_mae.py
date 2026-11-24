
import argparse
import csv
from pathlib import Path


def read_actual(data_dir):
    actual = {}

    with open(data_dir / "workload.csv", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["vm_id"], int(row["time_slot"]))
            actual[key] = float(row["actual_cpu_mips"])

    return actual


def read_predictions(prediction_file):
    predictions = {}

    with open(prediction_file, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["vm_id"], int(row["target_time_slot"]))
            predictions[key] = float(row["predicted_cpu_mips"])

    return predictions


def calculate_mae(actual, predictions):
    errors = []

    for key, predicted in predictions.items():
        if key in actual:
            errors.append(abs(predicted - actual[key]))

    if not errors:
        raise ValueError("No matching actual and predicted records found.")

    return sum(errors) / len(errors), len(errors)


def calculate_previous_slot_mae(actual, target_keys):
    errors = []

    for vm_id, target_slot in target_keys:
        previous_key = (vm_id, target_slot - 1)

        if previous_key in actual and (vm_id, target_slot) in actual:
            predicted = actual[previous_key]
            real = actual[(vm_id, target_slot)]
            errors.append(abs(predicted - real))

    if not errors:
        raise ValueError("No matching previous-slot records found.")

    return sum(errors) / len(errors), len(errors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", required=True)
    args = parser.parse_args()

    data_dir = Path(args.data)
    prediction_file = Path(args.predictions)

    actual = read_actual(data_dir)
    ml_predictions = read_predictions(prediction_file)

    ml_mae, ml_count = calculate_mae(actual, ml_predictions)

    prev_mae, prev_count = calculate_previous_slot_mae(
        actual, ml_predictions.keys()
    )

    print("\n========== MAE RESULTS ==========")
    print(f"ML prediction MAE:       {ml_mae:.3f} MIPS")
    print(f"Previous-slot MAE:       {prev_mae:.3f} MIPS")
    print(f"ML evaluated records:    {ml_count}")
    print(f"Previous-slot records:   {prev_count}")

    improvement = (prev_mae - ml_mae) / prev_mae * 100 if prev_mae else 0
    print(f"ML improvement:          {improvement:.2f}%")
    print("=================================\n")


if __name__ == "__main__":
    main()
