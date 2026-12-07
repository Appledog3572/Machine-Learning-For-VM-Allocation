"""High-load ratio per workload type, grouped like the teammate's CloudSim figure (bars = mean of test1/2/3)."""
import matplotlib
import numpy as np
import pandas as pd
import os
RES = "results_" + os.environ["MSIM_EXP"] if os.environ.get("MSIM_EXP") else "results"
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = [   # (method name in the results, legend label, colour)
    ("traditional (team baseline)", "load-prev + reactive migration (C baseline)", "#f0a500"),
    ("best rule-only", "rule-only: max3 x1.15 + trend migration", "#8c8c8c"),
    ("team final: ML placement + host RF", "load-ml + host-ML migration (C final)", "#2a7de1"),
    ("best new (this experiment)", "VM-quantile ML + LightGBM host migration (new)", "#7b3fbf"),
    ("no migration limit (lowest on validation)", "load-ml x1.1 + migrate at 70% (no migration limit)", "#00b894"),
    ("oracle fut12 placement + oracle migration", "oracle: actual future load (reference)", "#333333"),
]
TYPES = [("azure", "Azure (scaled)"), ("periodic", "Periodic"), ("steady", "Steady"), ("ramp", "Stress-Ramp"),
         ("sudden", "Stress-Sudden"), ("bursty", "Bursty"), ("pressure", "Pressure"), ("mixed", "Mixed")]

df = pd.concat([pd.read_csv(f"{RES}/test_cases.csv"), pd.read_csv(f"{RES}/oracle_cases.csv")])
g = df.groupby(["method", "type", "split"])[["high", "host_slots"]].sum()
ratio = (g.high / g.host_slots).groupby(["method", "type"]).mean()      # mean of the 3 test sets
ratio.unstack().to_csv(f"{RES}/by_workload_ratio.csv")

plt.rcParams["font.family"] = "sans-serif"
fig, ax = plt.subplots(figsize=(15, 7))
x = np.arange(len(TYPES)); w = 0.8 / len(METHODS)
for i, (m, label, col) in enumerate(METHODS):
    vals = [ratio.get((m, t), np.nan) for t, _ in TYPES]
    ax.bar(x + (i - (len(METHODS) - 1) / 2) * w, vals, w, color=col, label=label)
ax.set_xticks(x, [n for _, n in TYPES], rotation=12, fontsize=12)
ax.set_xlabel("Workload", fontsize=13); ax.set_ylabel("High-Load Ratio", fontsize=13)
ax.set_title("High-Load Ratio Across Placement + Migration Strategies", fontsize=16)
ax.yaxis.grid(True, color="#e5e5e5"); ax.set_axisbelow(True)
ax.legend(title="Placement + Migration", fontsize=11, title_fontsize=12, loc="upper left")
notes = ("load-ml = place by the team's ML-predicted 1-hour VM peak; VM-quantile ML = new LightGBM q50 VM-peak model; "
         "load-prev = place by last slot's load; rule-only max3 = max of last 3 slots.\n"
         "Reactive migration = move a VM after its host exceeds 85% in the previous slot; host-ML = C's RF (P > 0.2); "
         "new = LightGBM host model (P > 0.15, up to 2 rounds per slot).\n"
         "Oracle = placement by the actual next-hour peak and migration on the actual current load: not realizable, "
         "shows the room left for prediction. Mean migrations per scenario: C final 1.0, new 0.9, no limit 22.3, oracle 0.2.\n"
         "Each workload = 3 test sets x 20 scenarios (8 hosts x 8 PE, 60 VMs); bars = mean of the 3 test sets; "
         "Python slot simulator, replayed in CloudSim Plus with identical results. Steady: no high-load slots.")
fig.text(0.01, 0.005, notes, fontsize=9, color="#555", va="bottom")
plt.tight_layout(rect=(0, 0.11, 1, 1))
plt.savefig(f"{RES}/by_workload.png", dpi=130)
print(ratio.unstack().loc[[m for m, _, _ in METHODS], [t for t, _ in TYPES]].round(5).to_string())
