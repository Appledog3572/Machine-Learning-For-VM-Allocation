#!/usr/bin/env python3
"""
重畫同學的三張圖，ML 部分換成我們的模型（讀 ml_prediction/c_charts/）：
  1. high_load_ratio.png      各放置策略的高負載比例（需要先跑 run_compare.ps1 -Base ml_prediction\\c_charts）
  2. mae_comparison.png       ML vs 沿用上一格的 MAE
  3. ml_improvement.png       ML 相對沿用上一格的改善百分比

用法：python plot_charts.py --base <repo>/ml_prediction/c_charts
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
POL = ["best-fit", "first-fit", "load-ml", "load-prev"]
POL_COL = {"best-fit": "#2a78d6", "first-fit": "#eb6834", "load-ml": "#1baf7a", "load-prev": "#eda100"}
ML, BASE = "#2a78d6", "#eb6834"


def labels(ax, bars, fmt):
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v, fmt(v), ha="center", va="bottom" if v >= 0 else "top",
                fontsize=8, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--mae", default="mae.csv", help="含 workload, ml_mae, previous_slot_mae, ml_improvement_percent")
    ap.add_argument("--ml-strategy", default="load-ml", help="sim/ 底下代表我們 ML 的策略資料夾名稱")
    ap.add_argument("--suffix", default="", help="輸出檔名後綴，例如 _univ")
    ap.add_argument("--ml-label", default="ML Prediction (ours)")
    args = ap.parse_args()
    out = os.path.join(args.base, "figures")
    os.makedirs(out, exist_ok=True)
    setup_fonts()
    mae = pd.read_csv(os.path.join(args.base, args.mae)).set_index("workload").loc[ORDER]

    # ---- 圖 2：MAE
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(ORDER)); w = 0.36
    labels(ax, ax.bar(x - w / 2, mae.ml_mae, w * 0.94, color=ML, label=args.ml_label), lambda v: f"{v:.1f}")
    labels(ax, ax.bar(x + w / 2, mae.previous_slot_mae, w * 0.94, color=BASE, label="Previous-Slot Baseline"),
           lambda v: f"{v:.1f}")
    ax.set_xticks(x, ORDER, rotation=15)
    ax.set_ylabel("MAE (MIPS)")
    ax.set_title("CPU Prediction Accuracy Comparison", color=INK)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"mae_comparison{args.suffix}.png"), dpi=180); plt.close(fig)

    # ---- 圖 3：改善百分比
    fig, ax = plt.subplots(figsize=(9, 5))
    v = mae.ml_improvement_percent
    bars = ax.bar(ORDER, v, 0.6, color=[ML if t >= 0 else BASE for t in v])
    labels(ax, bars, lambda t: f"{t:+.1f}%")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_ylabel("ML Improvement (%)")
    ax.set_title("ML Prediction Improvement Over Previous-Slot Baseline", color=INK)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"ml_improvement{args.suffix}.png"), dpi=180); plt.close(fig)

    # ---- 圖 1：高負載比例（模擬結果）
    rows = []
    for f in glob.glob(os.path.join(args.base, "sim", "*", "*", "summary.csv")):
        case, method = f.split(os.sep)[-3:-1]
        d = pd.read_csv(f).drop(columns=["data"], errors="ignore")
        d["workload"], d["strategy"] = case, method
        rows.append(d)
    if not rows:
        print("還沒有模擬結果，先跑 run_compare.ps1 -Base ml_prediction\\c_charts；圖 2、3 已輸出")
        return
    s = pd.concat(rows, ignore_index=True)
    s.to_csv(os.path.join(args.base, "sim_summary.csv"), index=False)
    p = s.pivot(index="workload", columns="strategy", values="high_load_ratio").reindex(ORDER)
    p["load-ml"] = p[args.ml_strategy]
    p = p[POL]
    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.2
    for i, pol in enumerate(POL):
        bars = ax.bar(x + (i - 1.5) * w, p[pol], w * 0.92, color=POL_COL[pol], label=pol)
        labels(ax, bars, lambda t: f"{t:.3f}" if t > 0 else "0")
    ax.set_xticks(x, ORDER, rotation=15)
    ax.set_xlabel("Workload"); ax.set_ylabel("High-Load Ratio")
    ax.set_title(f"High-Load Ratio Across Placement Strategies (load-ml = {args.ml_label})", color=INK)
    ax.grid(axis="x", visible=False)
    ax.legend(title="Placement Strategy", frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"high_load_ratio{args.suffix}.png"), dpi=180); plt.close(fig)
    print(p.round(4).to_string())


if __name__ == "__main__":
    main()
