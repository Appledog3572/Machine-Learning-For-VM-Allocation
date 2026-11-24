
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path("out")
OUT.mkdir(exist_ok=True)

# Load experiment results
mae = pd.read_csv(OUT / "mae_results.csv")
placement = pd.read_csv(OUT / "placement_results.csv")

# Graph 1: MAE comparison
plt.figure(figsize=(10, 6))
x = range(len(mae))
width = 0.35

plt.bar(
    [i - width / 2 for i in x],
    mae["ml_mae"],
    width,
    label="ML Prediction"
)
plt.bar(
    [i + width / 2 for i in x],
    mae["previous_slot_mae"],
    width,
    label="Previous-Slot Baseline"
)

plt.xticks(list(x), mae["workload"], rotation=15)
plt.ylabel("MAE (MIPS)")
plt.title("CPU Prediction Accuracy Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "mae_comparison.png", dpi=300)
plt.close()

# Graph 2: ML improvement
plt.figure(figsize=(10, 6))
colors = [
    "green" if value >= 0 else "red"
    for value in mae["ml_improvement_percent"]
]

plt.bar(
    mae["workload"],
    mae["ml_improvement_percent"],
    color=colors
)
plt.axhline(0, linewidth=1)
plt.ylabel("ML Improvement (%)")
plt.title("ML Prediction Improvement Over Previous-Slot Baseline")
plt.tight_layout()
plt.savefig(OUT / "ml_improvement.png", dpi=300)
plt.close()

# Graph 3: High-load ratio by strategy
pivot = placement.pivot(
    index="workload",
    columns="policy",
    values="high_load_ratio"
)

pivot.plot(kind="bar", figsize=(11, 6))
plt.ylabel("High-Load Ratio")
plt.xlabel("Workload")
plt.title("High-Load Ratio Across Placement Strategies")
plt.xticks(rotation=15)
plt.legend(title="Placement Strategy")
plt.tight_layout()
plt.savefig(OUT / "high_load_comparison.png", dpi=300)
plt.close()

print("Successfully generated 3 graphs:")
print(OUT / "mae_comparison.png")
print(OUT / "ml_improvement.png")
print(OUT / "high_load_comparison.png")
