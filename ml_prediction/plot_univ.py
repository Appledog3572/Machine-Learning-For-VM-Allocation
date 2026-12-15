#!/usr/bin/env python3
"""
通用模型（univ.py）的圖，讀 ml_prediction/c_charts/：
  univ_mae_comparison.png   上一格 / 各負載分開（自選模型）/ 舊通用 RF / 新通用 ML / 新通用 + 線上選擇
  univ_ml_improvement.png   上面四種 ML 相對上一格的改善 %
  univ_leave_one_out.png    留一類測試：看過 vs 沒看過該負載時的改善 %
  univ_high_load_ratio.png  高負載比例（需要先跑 run_compare.ps1 -Base ml_prediction\\c_charts）

用法：python plot_univ.py --base <repo>/ml_prediction/c_charts
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plots import setup_fonts, INK, INK2

ORDER = ["Azure", "Periodic", "Steady", "Stress-Ramp", "Stress-Sudden"]
VERS = [("per_workload_best", "Per-workload models (best per workload)", "#2a78d6"),
        ("rf_universal_old", "Universal RF, before fixes", "#1baf7a"),
        ("univ_ml", "Universal model, fixed", "#eda100"),
        ("univ_select", "Universal model + online selection", "#e87ba4")]
BASE_COL = "#eb6834"
POL = [("best-fit", "best-fit", "#2a78d6"), ("first-fit", "first-fit", "#eb6834"),
       ("load-prev", "load-prev", "#1baf7a"), ("load-ml", "ML: per-workload", "#eda100"),
       ("ml-univ", "ML: universal", "#e87ba4"), ("ml-univ-select", "ML: universal + selection", "#008300")]


def labels(ax, bars, fmt, size=7):
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v, fmt(v), ha="center", va="bottom" if v >= 0 else "top",
                fontsize=size, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    args = ap.parse_args()
    out = os.path.join(args.base, "figures")
    setup_fonts()
    r = pd.read_csv(os.path.join(args.base, "mae_univ.csv")).set_index("workload").loc[ORDER]
    x = np.arange(len(ORDER))

    fig, ax = plt.subplots(figsize=(12, 5.4))
    w = 0.16
    series = [("previous_slot_mae", "Previous-Slot Baseline", BASE_COL)] + VERS
    for i, (k, lab, c) in enumerate(series):
        labels(ax, ax.bar(x + (i - 2) * w, r[k], w * 0.9, color=c, label=lab), lambda v: f"{v:.1f}", 6.5)
    ax.set_xticks(x, ORDER)
    ax.set_ylabel("MAE (MIPS)")
    ax.set_title("CPU Prediction Accuracy: per-workload vs universal model", color=INK)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "univ_mae_comparison.png"), dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5.4))
    w = 0.2
    for i, (k, lab, c) in enumerate(VERS):
        labels(ax, ax.bar(x + (i - 1.5) * w, r[k + "_impr_%"], w * 0.9, color=c, label=lab),
               lambda t: f"{t:+.1f}%", 6.5)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, ORDER)
    ax.set_ylabel("Improvement over previous slot (%)")
    ax.set_title("ML Improvement Over Previous-Slot Baseline", color=INK)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "univ_ml_improvement.png"), dpi=180); plt.close(fig)

    l = pd.read_csv(os.path.join(args.base, "univ_leave_one_out.csv")).set_index("held_out").loc[ORDER]
    seen = lambda c: (l.prev - l[c]) / l.prev * 100
    fig, ax = plt.subplots(figsize=(11, 5.2))
    w = 0.2
    for i, (vals, lab, c) in enumerate([(seen("seen_ml"), "Universal, workload seen in training", "#eda100"),
                                        (l.unseen_ml_impr_pct, "Universal, workload NOT seen", "#2a78d6"),
                                        (seen("seen_select"), "+ selection, seen", "#e87ba4"),
                                        (l.unseen_select_impr_pct, "+ selection, NOT seen", "#1baf7a")]):
        labels(ax, ax.bar(x + (i - 1.5) * w, vals, w * 0.9, color=c, label=lab), lambda t: f"{t:+.1f}%", 6.5)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, ORDER)
    ax.set_ylabel("Improvement over previous slot (%)")
    ax.set_title("Leave-one-workload-out: how the universal model copes with an unseen workload", color=INK)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "univ_leave_one_out.png"), dpi=180); plt.close(fig)

    rows = []
    for f in glob.glob(os.path.join(args.base, "sim", "*", "*", "summary.csv")):
        case, method = f.split(os.sep)[-3:-1]
        d = pd.read_csv(f).drop(columns=["data"], errors="ignore")
        d["workload"], d["strategy"] = case, method
        rows.append(d)
    if not rows:
        print("還沒有模擬結果；MAE、改善 %、留一類三張圖已輸出")
        return
    s = pd.concat(rows, ignore_index=True)
    p = s.pivot(index="workload", columns="strategy", values="high_load_ratio").reindex(ORDER)
    pol = [t for t in POL if t[0] in p.columns]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    w = 0.8 / len(pol)
    for i, (k, lab, c) in enumerate(pol):
        bars = ax.bar(x + (i - (len(pol) - 1) / 2) * w, p[k], w * 0.9, color=c, label=lab)
        labels(ax, bars, lambda t: f"{t:.3f}" if t > 0 else "0", size=6.5)
    ax.set_xticks(x, ORDER)
    ax.set_xlabel("Workload"); ax.set_ylabel("High-Load Ratio")
    ax.set_title("High-Load Ratio Across Placement Strategies", color=INK)
    ax.grid(axis="x", visible=False)
    ax.legend(title="Placement Strategy", frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "univ_high_load_ratio.png"), dpi=180); plt.close(fig)
    print(p[[k for k, _, _ in pol]].round(4).to_string())


if __name__ == "__main__":
    main()
