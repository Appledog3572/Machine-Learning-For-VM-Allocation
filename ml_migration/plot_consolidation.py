import matplotlib
import pandas as pd
import os
RES = "results_" + os.environ["MSIM_EXP"] if os.environ.get("MSIM_EXP") else "results"
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
for f in ("Microsoft JhengHei", "Microsoft YaHei"):
    if any(f == x.name for x in fm.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [f]; break
plt.rcParams["axes.unicode_minus"] = False
d = pd.read_csv(f"{RES}/consolidation_summary.csv")
N_ALL = len(pd.read_csv(f"{RES}/consolidation_cases.csv", usecols=["split", "type", "case"]).drop_duplicates())
zh = {"first-fit": "first-fit", "first-fit + migration": "first-fit+遷移", "best-fit": "best-fit",
      "best-fit + migration": "best-fit+遷移", "worst-fit": "worst-fit", "worst-fit + migration": "worst-fit+遷移",
      "traditional load-prev + migration": "傳統(C基準)", "C final: ML placement + host RF": "C最終(ML)",
      "best rule-only (val)": "純規則最佳", "best new ML (val)": "新方法最佳"}
order = ["off", "0.2", "0.3", "0.4", "0.5"]
fig, ax = plt.subplots(figsize=(11, 6.5))
cm = plt.get_cmap("tab10")
for i, (name, g) in enumerate(d.groupby("strategy", sort=False)):
    g = g.set_index("cons").loc[order]
    ax.plot(g.energy_per_case, g.high_pct, "-", color=cm(i), lw=1.2, alpha=.8)
    ax.scatter(g.energy_per_case.iloc[1:], g.high_pct.iloc[1:], color=cm(i), s=18)
    ax.scatter(g.energy_per_case.iloc[:1], g.high_pct.iloc[:1], color=cm(i), s=70, marker="s", edgecolor="k",
               label=zh[name])
ax.set_xlabel("每場景耗電 kWh（越左越省）"); ax.set_ylabel("高負載 %（越低越好）")
ax.set_title(f"低負載整併：方塊 = 不整併，點 = 整併門檻 0.2→0.5（test1–3，{N_ALL} 場景）")
ax.legend(fontsize=9, ncol=2); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{RES}/consolidation.png", dpi=130)
