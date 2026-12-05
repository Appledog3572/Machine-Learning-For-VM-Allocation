#!/usr/bin/env python3
"""
把 c_compare（20 組測資）畫成同學的三張圖格式：只比較 best-fit、first-fit、load-prev、load-ml（ML = 通用模型）。

  high_load_ratio_universal.png   各放置策略的高負載比例（同組測資合併：超過 85% 的主機時段 ÷ 全部主機時段）
  mae_comparison_universal.png    ML vs 沿用上一格的 MAE（同組測資以筆數加權）
  ml_improvement_universal.png    ML 相對沿用上一格的改善百分比
  另寫出 mae_universal.csv、high_load_ratio_universal.csv

用法：python plot_compare_charts.py --base <repo>/ml_prediction/c_compare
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

GROUPS = [("azure_v2_5vm", "Azure 5 VMs"), ("azure_v2_50vm", "Azure 50 VMs"),
          ("azure_peak_holdout", "Azure Peak\n(12 cases)"), ("stress_ramp", "Stress-Ramp\n(3 seeds)"),
          ("stress_sudden", "Stress-Sudden\n(3 seeds)")]
POL = ["best-fit", "first-fit", "load-ml", "load-prev"]
POL_COL = {"best-fit": "#2a78d6", "first-fit": "#eb6834", "load-ml": "#1baf7a", "load-prev": "#eda100"}
ML, BASE = "#2a78d6", "#eb6834"


def group(c):
    if c.startswith("peak_case"): return "azure_peak_holdout"
    if c.startswith("stress_ramp"): return "stress_ramp"
    if c.startswith("stress_sudden"): return "stress_sudden"
    return c


def labels(ax, bars, fmt):
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v, fmt(v), ha="center", va="bottom" if v >= 0 else "top",
                fontsize=8, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ml-method", default="univ_ml", help="mae.csv 裡代表 ML 的 method")
    ap.add_argument("--ml-strategy", default="ml-univ", help="sim/ 底下代表 ML 的策略資料夾")
    ap.add_argument("--ml-label", default="universal model")
    args = ap.parse_args()
    out = os.path.join(args.base, "figures")
    os.makedirs(out, exist_ok=True)
    setup_fonts()
    keys, names = [g for g, _ in GROUPS], [n for _, n in GROUPS]
    x = np.arange(len(GROUPS))

    # ---- MAE（同組以筆數加權）
    m = pd.read_csv(os.path.join(args.base, "mae.csv"))
    m = m[m.method.isin(["load_prev", args.ml_method])].assign(group=lambda d: d.case.map(group))
    g = m.assign(w=m.mae_all * m.n).groupby(["group", "method"]).agg(w=("w", "sum"), n=("n", "sum"))
    g = (g.w / g.n).unstack().loc[keys]
    mae = pd.DataFrame({"workload": keys, "ml_mae": g[args.ml_method].round(3).values,
                        "previous_slot_mae": g["load_prev"].round(3).values})
    mae["ml_improvement_percent"] = ((mae.previous_slot_mae - mae.ml_mae) / mae.previous_slot_mae * 100).round(2)
    mae.to_csv(os.path.join(args.base, "mae_universal.csv"), index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    w = 0.36
    labels(ax, ax.bar(x - w / 2, mae.ml_mae, w * 0.94, color=ML, label=f"ML Prediction ({args.ml_label})"),
           lambda v: f"{v:.1f}")
    labels(ax, ax.bar(x + w / 2, mae.previous_slot_mae, w * 0.94, color=BASE, label="Previous-Slot Baseline"),
           lambda v: f"{v:.1f}")
    ax.set_xticks(x, names)
    ax.set_ylabel("MAE (MIPS)")
    ax.set_title("CPU Prediction Accuracy Comparison", color=INK)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "mae_comparison_universal.png"), dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    v = mae.ml_improvement_percent
    labels(ax, ax.bar(names, v, 0.6, color=[ML if t >= 0 else BASE for t in v]), lambda t: f"{t:+.1f}%")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_ylabel("ML Improvement (%)")
    ax.set_title("ML Prediction Improvement Over Previous-Slot Baseline", color=INK)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "ml_improvement_universal.png"), dpi=180); plt.close(fig)

    # ---- 高負載比例（同組合併主機時段）
    rows = []
    for f in glob.glob(os.path.join(args.base, "sim", "*", "*", "summary.csv")):
        case, method = f.split(os.sep)[-3:-1]
        d = pd.read_csv(f).drop(columns=["data"], errors="ignore")
        d["case"], d["strategy"] = case, method
        rows.append(d)
    if not rows:
        print("還沒有模擬結果，先跑 run_compare.ps1；MAE 兩張圖已輸出")
        return
    s = pd.concat(rows, ignore_index=True)
    s["group"] = s.case.map(group)
    s["strategy"] = s.strategy.replace({args.ml_strategy: "load-ml_"})
    s = s[s.strategy.isin(["best-fit", "first-fit", "load-prev", "load-ml_"])]
    s["strategy"] = s.strategy.replace({"load-ml_": "load-ml"})
    a = s.groupby(["group", "strategy"])[["high_load_slots", "host_slots"]].sum()
    p = (a.high_load_slots / a.host_slots).unstack().loc[keys, POL]
    p.round(4).to_csv(os.path.join(args.base, "high_load_ratio_universal.csv"))
    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.2
    for i, pol in enumerate(POL):
        labels(ax, ax.bar(x + (i - 1.5) * w, p[pol], w * 0.92, color=POL_COL[pol], label=pol),
               lambda t: f"{t:.3f}" if t > 0 else "0")
    ax.set_xticks(x, names)
    ax.set_xlabel("Workload"); ax.set_ylabel("High-Load Ratio")
    ax.set_title(f"High-Load Ratio Across Placement Strategies (load-ml = {args.ml_label})", color=INK)
    ax.grid(axis="x", visible=False)
    ax.legend(title="Placement Strategy", frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "high_load_ratio_universal.png"), dpi=180); plt.close(fig)
    print(mae.to_string(index=False)); print(p.round(4).to_string())


if __name__ == "__main__":
    main()
