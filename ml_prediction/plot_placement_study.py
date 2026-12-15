#!/usr/bin/env python3
"""畫第 16 節的圖：placement_study/ 底下 tradeoff_no_migration.png、migration_tradeoff.png。
用法：python plot_placement_study.py（先跑 python placement_study.py all）"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plots import setup_fonts, INK, INK2

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "placement_study")


def main():
    setup_fonts()
    g = pd.read_csv(os.path.join(D, "sweep_summary.csv"))
    M = [("prev", "Previous slot × k", "#eb6834"), ("hist-max12", "Max of last 12 slots × k", "#eda100"),
         ("ml-next", "ML next-slot × k", "#1baf7a"), ("ml-peak1h", "ML 1-hour peak × k", "#2a78d6")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, (xc, xl) in zip(axes, [("reject_pct", "Rejected VMs (%)"), ("hosts", "Average hosts in use")]):
        for m, lab, c in M:
            s = g[g.method == m].sort_values("k")
            ax.plot(s[xc], s.high_load_pct, "-o", color=c, lw=2, ms=5, label=lab)
            k1 = s[s.k == 1.0].iloc[0]
            ax.annotate("×1.00", (k1[xc], k1.high_load_pct), textcoords="offset points", xytext=(6, 4), fontsize=8, color=c)
        for pol, mk, dy in [("first-fit", "s", -12), ("best-fit", "D", 6)]:
            s = g[g.method == pol].iloc[0]
            ax.scatter(s[xc], s.high_load_pct, marker=mk, s=50, color=INK2, zorder=3)
            ax.annotate(pol, (s[xc], s.high_load_pct), textcoords="offset points", xytext=(-48, dy), fontsize=8, color=INK2)
        ax.set_xlabel(xl); ax.grid(alpha=.4)
    axes[0].set_ylabel("High-load ratio (%) — lower is better")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("No migration, 40 pressure scenarios: overload vs. cost (each point = safety factor k, 0.95–1.45)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(D, "tradeoff_no_migration.png"), dpi=170); plt.close(fig)

    g = pd.read_csv(os.path.join(D, "mig_sweep_summary.csv"))
    S = [("prev (reactive)", "Previous slot × k (react after overload)", "#eb6834", "-"),
         ("ML next (universal v2)", "ML next-slot × k — never saw this workload", "#1baf7a", "--"),
         ("ML next (trained incl. pressure type)", "ML next-slot × k — trained incl. this workload type", "#1baf7a", "-"),
         ("ML peak 1h (trained incl. pressure type)", "ML 1-hour peak × k — trained incl. this workload type", "#2a78d6", "-")]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for m, lab, c, ls in S:
        s = g[(g.method == m) & (g.k >= 0.95) & (g.k <= 1.15)].sort_values("k")
        ax.plot(s.mig, s.high_load_pct, ls, marker="o", color=c, lw=2, ms=5, label=lab)
        for _, r in s[s.k.isin([1.0, 1.1])].iterrows():
            ax.annotate(f"×{r.k:.2f}", (r.mig, r.high_load_pct), textcoords="offset points", xytext=(5, 5), fontsize=8, color=c)
    p = g[g.method == "perfect next"].iloc[0]
    ax.scatter(p.mig, p.high_load_pct, marker="*", s=220, color=INK, zorder=4, label="Perfect next-slot prediction")
    ax.set_xscale("log"); ax.set_xlabel("Total migrations over 40 scenarios (log scale)")
    ax.set_ylabel("High-load ratio (%) — lower is better")
    ax.set_title("With predictive migration: overload vs. number of migrations (40 pressure scenarios)", color=INK, loc="left")
    ax.grid(alpha=.4); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(D, "migration_tradeoff.png"), dpi=170)


if __name__ == "__main__":
    main()
