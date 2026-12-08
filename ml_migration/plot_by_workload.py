"""High-load ratio per workload type, grouped like the teammate's CloudSim figure (bars = mean of test1/2/3)."""
import matplotlib
import numpy as np
import pandas as pd
import os
RES = "results_" + os.environ["MSIM_EXP"] if os.environ.get("MSIM_EXP") else "results"
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = os.environ.get("MSIM_EXP", "")
# legend text for the configs each experiment selected on validation (see the README)
DESC = {"": dict(rule="rule-only: max3 x1.15 + trend migration",
                 new="VM-quantile ML (q50) + LightGBM host migration (new)",
                 nolimit="load-ml x1.1 + migrate at 70% (no migration limit)",
                 newnote="VM-quantile ML = new LightGBM q50 VM-peak model; new host model = LightGBM, 40 features "
                         "(P > 0.15, up to 2 rounds per slot)"),
        "big": dict(rule="rule-only: max12 x1.0 + reactive migration",
                    new="VM-quantile ML (q90 x0.95) + LightGBM host migration (new)",
                    nolimit="max12 placement + q97 host-load migration at 78% (no migration limit)",
                    newnote="VM-quantile ML = new LightGBM q90 VM-peak model x0.95; new host model = LightGBM on C's 22 "
                            "features (P > 0.15, smallest-RAM VM first, target host P <= 0.3)")}[EXP]
METHODS = [   # (method name in the results, legend label, colour)
    ("traditional (team baseline)", "load-prev + reactive migration (C baseline)", "#f0a500"),
    ("best rule-only", DESC["rule"], "#8c8c8c"),
    ("team final: ML placement + host RF", "load-ml + host-ML migration (C final)", "#2a7de1"),
    ("best new (this experiment)", DESC["new"], "#7b3fbf"),
    ("no migration limit (lowest on validation)", DESC["nolimit"], "#00b894"),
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
summ = pd.concat([pd.read_csv(f"{RES}/test_summary.csv"), pd.read_csv(f"{RES}/oracle_summary.csv")]).set_index("method")
mig = {k: summ.loc[m, "mig_per_case"] for k, m in (("C final", METHODS[2][0]), ("new", METHODS[3][0]),
                                                     ("no limit", METHODS[4][0]), ("oracle", METHODS[5][0]))}
n_per = int(df[df.method == METHODS[0][0]].groupby(["type", "split"]).size().iloc[0])
notes = ("load-ml = place by the team's ML-predicted 1-hour VM peak; load-prev = place by last slot's load; "
         "max3 / max12 = max of the last 3 / 12 slots.\n"
         "Reactive migration = move a VM after its host exceeds 85% in the previous slot; host-ML = C's host classifier (P > 0.2).\n"
         + DESC["newnote"] + ".\n"
         "Oracle = placement by the actual next-hour peak and migration on the actual current load: not realizable, "
         "shows the room left for prediction. Mean migrations per scenario: "
         + ", ".join(f"{k} {v:.2g}" for k, v in mig.items()) + ".\n"
         f"Each workload = 3 test sets x {n_per} scenarios (8 hosts x 8 PE, 60 VMs); bars = mean of the 3 test sets; "
         "Python slot simulator, replayed in CloudSim Plus with identical results. Steady: no high-load slots.")
fig.text(0.01, 0.005, notes, fontsize=9, color="#555", va="bottom")
plt.tight_layout(rect=(0, 0.13, 1, 1))
plt.savefig(f"{RES}/by_workload.png", dpi=130)
print(ratio.unstack().loc[[m for m, _, _ in METHODS], [t for t, _ in TYPES]].round(5).to_string())
