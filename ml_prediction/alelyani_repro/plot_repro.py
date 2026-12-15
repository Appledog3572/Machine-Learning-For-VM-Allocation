#!/usr/bin/env python3
"""畫第 17 節的圖：alelyani_repro/results/energy.png、energy_vs_overload.png，並寫出逐組配對比較 paired_changes.csv。"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from plots import setup_fonts, INK, INK2

R = os.path.join(HERE, "results")
COL = {"Baseline": "#eb6834", "Alelyani": "#2a78d6", "Ablation": "#1baf7a", "Ours": "#eda100"}
NUDGE = {"Alelyani, random types": (7, 8), "Alelyani, no types (all type 1)": (7, -12)}


def main():
    setup_fonts()
    d = pd.read_csv(os.path.join(R, "scheduling_runs.csv"))
    order = list(dict.fromkeys(d.algorithm))
    g = d.groupby("algorithm").agg(e=("energy_kwh", "mean"), es=("energy_kwh", "std"), o=("overloaded_pm_slots", "mean"),
                                   os_=("overloaded_pm_slots", "std"), grp=("group", "first")).loc[order]
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(g))[::-1]
    ax.barh(y, g.e, xerr=g.es, color=[COL[x] for x in g.grp], height=0.65, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    for yi, (n, r) in zip(y, g.iterrows()):
        ax.text(r.e + r.es + 6, yi, f"{r.e:.0f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, g.index, fontsize=9)
    ax.set_xlabel("Total energy (kWh), mean ± sd over 5 job traces — lower is better")
    ax.set_title("Adapted reproduction of Alelyani (2026) on Azure V2: energy", color=INK, loc="left")
    ax.legend(handles=[Patch(color=c, label=k) for k, c in COL.items()], frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False); fig.tight_layout(); fig.savefig(os.path.join(R, "energy.png"), dpi=170); plt.close(fig)

    h = g[~g.index.str.contains("literal|Round robin")]
    fig, ax = plt.subplots(figsize=(10, 6))
    for n, r in h.iterrows():
        ax.errorbar(r.e, r.o, xerr=r.es, yerr=r.os_, fmt="o", ms=8, color=COL[r.grp], ecolor=COL[r.grp], elinewidth=1, capsize=2)
        ax.annotate(n, (r.e, r.o), textcoords="offset points", xytext=NUDGE.get(n, (7, 4)), fontsize=8, color=INK)
    ax.set_xlabel("Total energy (kWh) — lower is better")
    ax.set_ylabel("Overloaded host-slots (CPU > 75%) — lower is better")
    ax.set_title("Energy vs. overload (spread-everything baselines at ~510–560 kWh omitted)", color=INK, loc="left")
    ax.legend(handles=[Patch(color=c, label=k) for k, c in COL.items()], frameon=False, loc="upper right"); ax.grid(alpha=.4)
    fig.tight_layout(); fig.savefig(os.path.join(R, "energy_vs_overload.png"), dpi=170)

    p = d.pivot(index="seed", columns="algorithm", values="energy_kwh")
    o = d.pivot(index="seed", columns="algorithm", values="overloaded_pm_slots")
    A, P = "Alelyani (active PMs), ML types", "Alelyani, ML types + 1-hour peak estimates"
    pairs = [("energy", p, A, "First-fit + threshold"), ("energy", p, A, "MBFA (best-fit + threshold)"),
             ("energy", p, A, "MFFA (literal: least-loaded of all PMs)"), ("energy", p, A, "Round robin + threshold"),
             ("energy", p, A, "Sercon"), ("energy", p, A, "Alelyani, no types (all type 1)"),
             ("overload", o, A, "Alelyani, no types (all type 1)"),
             ("overload", o, "Alelyani, perfect types", "Alelyani, no types (all type 1)"),
             ("overload", o, "Alelyani, random types", "Alelyani, no types (all type 1)"),
             ("energy", p, P, A), ("overload", o, P, A),
             ("energy", p, "MBFA + 1-hour peak estimates", "MBFA (best-fit + threshold)"),
             ("overload", o, "MBFA + 1-hour peak estimates", "MBFA (best-fit + threshold)"),
             ("energy", p, P, "First-fit + threshold"), ("overload", o, P, "First-fit + threshold")]
    rows = []
    for m, t, a, b in pairs:
        r = (t[a] / t[b] - 1) * 100
        rows.append(dict(metric=m, algorithm=a, vs=b, mean_change_pct=round(r.mean(), 1), min=round(r.min(), 1), max=round(r.max(), 1)))
    pd.DataFrame(rows).to_csv(os.path.join(R, "paired_changes.csv"), index=False)


if __name__ == "__main__":
    main()
