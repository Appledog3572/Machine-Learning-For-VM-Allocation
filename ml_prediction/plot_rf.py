#!/usr/bin/env python3
"""
全部改用 RF 的三張圖（讀 ml_prediction/c_charts/）：
  rf_mae_comparison.png   上一格 vs RF 分開訓練 vs RF 通用（自然比例）vs RF 通用（來源等權）
  rf_ml_improvement.png   三種 RF 相對上一格的改善 %
  rf_high_load_ratio.png  各放置策略的高負載比例（需要先跑 run_compare.ps1 -Base ml_prediction\\c_charts）

用法：python plot_rf.py --base <repo>/ml_prediction/c_charts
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
VERS = [("rf_split", "RF, per-workload"), ("rf_universal", "RF, universal (natural mix)"),
        ("rf_universal_bal", "RF, universal (sources balanced)")]
COL = {"baseline": "#eb6834", "rf_split": "#2a78d6", "rf_universal": "#1baf7a", "rf_universal_bal": "#eda100"}
POL = [("best-fit", "best-fit", "#2a78d6"), ("first-fit", "first-fit", "#eb6834"),
       ("load-prev", "load-prev", "#1baf7a"), ("ml-rf-split", "ML: RF per-workload", "#eda100"),
       ("ml-rf-universal", "ML: RF universal (natural)", "#e87ba4"),
       ("ml-rf-universal-bal", "ML: RF universal (balanced)", "#008300")]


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
    os.makedirs(out, exist_ok=True)
    setup_fonts()
    m = pd.read_csv(os.path.join(args.base, "mae_rf.csv"))
    mae = m.pivot(index="workload", columns="version", values="ml_mae").loc[ORDER]
    imp = m.pivot(index="workload", columns="version", values="ml_improvement_percent").loc[ORDER]
    prev = m.groupby("workload").previous_slot_mae.first().loc[ORDER]
    x = np.arange(len(ORDER))

    # ---- MAE
    fig, ax = plt.subplots(figsize=(11, 5.2))
    w = 0.2
    series = [("baseline", "Previous-Slot Baseline", prev)] + [(k, lab, mae[k]) for k, lab in VERS]
    for i, (k, lab, vals) in enumerate(series):
        labels(ax, ax.bar(x + (i - 1.5) * w, vals, w * 0.9, color=COL[k], label=lab), lambda v: f"{v:.1f}")
    ax.set_xticks(x, ORDER)
    ax.set_ylabel("MAE (MIPS)")
    ax.set_title("CPU Prediction Accuracy: Random Forest, per-workload vs universal", color=INK)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "rf_mae_comparison.png"), dpi=180); plt.close(fig)

    # ---- 改善 %
    fig, ax = plt.subplots(figsize=(11, 5.2))
    w = 0.26
    for i, (k, lab) in enumerate(VERS):
        labels(ax, ax.bar(x + (i - 1) * w, imp[k], w * 0.9, color=COL[k], label=lab), lambda t: f"{t:+.1f}%")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, ORDER)
    ax.set_ylabel("Improvement over previous slot (%)")
    ax.set_title("ML Improvement Over Previous-Slot Baseline (Random Forest)", color=INK)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "rf_ml_improvement.png"), dpi=180); plt.close(fig)

    # ---- 高負載比例
    rows = []
    for f in glob.glob(os.path.join(args.base, "sim", "*", "*", "summary.csv")):
        case, method = f.split(os.sep)[-3:-1]
        d = pd.read_csv(f).drop(columns=["data"], errors="ignore")
        d["workload"], d["strategy"] = case, method
        rows.append(d)
    if not rows:
        print("還沒有模擬結果，先跑 run_compare.ps1 -Base ml_prediction\\c_charts；MAE 與改善 % 兩張圖已輸出")
        return
    s = pd.concat(rows, ignore_index=True)
    s.to_csv(os.path.join(args.base, "sim_summary.csv"), index=False)
    p = s.pivot(index="workload", columns="strategy", values="high_load_ratio").reindex(ORDER)
    pol = [t for t in POL if t[0] in p.columns]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    w = 0.8 / len(pol)
    for i, (k, lab, c) in enumerate(pol):
        bars = ax.bar(x + (i - (len(pol) - 1) / 2) * w, p[k], w * 0.9, color=c, label=lab)
        labels(ax, bars, lambda t: f"{t:.3f}" if t > 0 else "0", size=6.5)
    ax.set_xticks(x, ORDER)
    ax.set_xlabel("Workload"); ax.set_ylabel("High-Load Ratio")
    ax.set_title("High-Load Ratio Across Placement Strategies (Random Forest predictors)", color=INK)
    ax.grid(axis="x", visible=False)
    ax.legend(title="Placement Strategy", frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "rf_high_load_ratio.png"), dpi=180); plt.close(fig)
    print(p[[k for k, _, _ in pol]].round(4).to_string())


if __name__ == "__main__":
    main()
