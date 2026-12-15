#!/usr/bin/env python3
"""
把 CloudSim 模擬結果與 MAE 畫成報告用的圖。

輸入（repo 的 ml_prediction/c_compare/）：sim/<測資>/<方法>/summary.csv、replay.json、host_slots.csv；mae.csv
輸出：ml_prediction/c_compare/figures/ 三張圖，以及 sim_summary.csv、comparison_table.csv

用法：python plot_team_comparison.py --base <repo>/ml_prediction/c_compare
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plots import setup_fonts, INK, INK2, GRID

# 參考調色盤（依固定順序指派，顏色跟著方法走）
COL = {"load-prev": "#eb6834", "ml-multiscale": "#1baf7a", "ml-ours-delta": "#eda100", "ml-ours-level": "#2a78d6",
       "ml-univ": "#e87ba4"}
LAB = {"load-prev": "沿用上一格", "ml-multiscale": "同學 multiscale",
       "ml-ours-delta": "我們 delta", "ml-ours-level": "我們 level", "ml-univ": "我們 通用模型"}
METHODS = list(COL)   # 沒有模擬結果的方法會在 main() 裡自動略過
MAE_KEY = {"load-prev": "load_prev", "ml-multiscale": "multiscale",
           "ml-ours-delta": "ours_delta", "ml-ours-level": "ours_level", "ml-univ": "univ_ml"}
GROUP_ZH = {"stress_ramp": "stress ramp\n（有前兆）", "stress_sudden": "stress sudden\n（突發）",
            "azure_peak_holdout": "Azure 尖峰留出\n（12 組）", "azure_v2_50vm": "Azure 50 台", "azure_v2_5vm": "Azure 5 台"}


def group(c):
    if c.startswith("peak_case"): return "azure_peak_holdout"
    if c.startswith("stress_ramp"): return "stress_ramp"
    if c.startswith("stress_sudden"): return "stress_sudden"
    return c


def load_sim(base):
    rows = []
    for f in glob.glob(os.path.join(base, "sim", "*", "*", "summary.csv")):
        case, method = f.split(os.sep)[-3:-1]
        d = pd.read_csv(f).drop(columns=["data"], errors="ignore")
        d["case"], d["method"] = case, method
        rows.append(d)
    s = pd.concat(rows, ignore_index=True)
    s["group"] = s.case.map(group)
    return s


def bar_group(ax, groups, values, ylabel, fmt):
    x = np.arange(len(groups))
    w = 0.8 / len(METHODS)
    for i, m in enumerate(METHODS):
        v = [values[g][m] for g in groups]
        bars = ax.bar(x + (i - (len(METHODS) - 1) / 2) * w, v, w * 0.92, color=COL[m], label=LAB[m])
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, max(val, 0), fmt(val), ha="center",
                    va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, [GROUP_ZH[g] for g in groups])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    args = ap.parse_args()
    fig_dir = os.path.join(args.base, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    setup_fonts()

    s = load_sim(args.base)
    global METHODS
    METHODS = [m for m in METHODS if m in set(s.method)]
    s.to_csv(os.path.join(args.base, "sim_summary.csv"), index=False)
    agg = s.groupby(["group", "method"]).agg(high=("high_load_slots", "sum"), slots=("host_slots", "sum"),
                                             rejected=("rejected", "sum"), hosts=("avg_hosts_in_use", "mean"))
    agg["high_ratio_pct"] = agg.high / agg.slots * 100

    mae = pd.read_csv(os.path.join(args.base, "mae.csv"))
    mae["group"] = mae.case.map(group)
    mae_g = (mae.assign(w=mae.mae_all * mae.n).groupby(["group", "method"]).agg(w=("w", "sum"), n=("n", "sum")))
    mae_g = (mae_g.w / mae_g.n).unstack()

    # 總表
    tab = agg.reset_index()
    tab["mae_all"] = [mae_g.loc[g, MAE_KEY[m]] if m in MAE_KEY else np.nan for g, m in zip(tab.group, tab.method)]
    tab.round(4).to_csv(os.path.join(args.base, "comparison_table.csv"), index=False)

    # ---- 圖 1：高負載主機時段數
    groups = ["stress_ramp", "stress_sudden", "azure_peak_holdout"]
    vals = {g: {m: int(agg.loc[(g, m), "high"]) for m in METHODS} for g in groups}
    fig, ax = plt.subplots(figsize=(9, 4))
    bar_group(ax, groups, vals, "超過 85% 的主機時段數（越少越好）", lambda v: f"{v}")
    ax.set_title("CloudSim Plus 模擬：高負載主機時段", color=INK, loc="left", fontsize=12)
    ax.legend(frameon=False, ncol=len(METHODS), loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(0.01, 0.01, "註：first-fit、best-fit 與「沿用上一格」結果相同；Azure 5 台、50 台各方法皆為 0。",
             fontsize=8.5, color=INK2)
    fig.savefig(os.path.join(fig_dir, "high_load_slots.png"), dpi=180)
    plt.close(fig)

    # ---- 圖 2：MAE 相對「沿用上一格」的變化
    groups2 = ["azure_v2_5vm", "azure_v2_50vm", "azure_peak_holdout", "stress_ramp", "stress_sudden"]
    rel = {g: {m: (mae_g.loc[g, MAE_KEY[m]] / mae_g.loc[g, "load_prev"] - 1) * 100 for m in METHODS} for g in groups2}
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(len(groups2)); ml = METHODS[1:]; w = 0.8 / len(ml)
    for i, m in enumerate(ml):
        v = [rel[g][m] for g in groups2]
        bars = ax.bar(x + (i - (len(ml) - 1) / 2) * w, v, w * 0.92, color=COL[m], label=LAB[m])
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val, f"{val:+.0f}%", ha="center",
                    va="bottom" if val >= 0 else "top", fontsize=8, color=INK)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [GROUP_ZH[g] for g in groups2])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("MAE 相對「沿用上一格」的變化（%）\n負值 = 比較準")
    ax.set_title("預測誤差（全執行期 MAE）", color=INK, loc="left", fontsize=12)
    ax.legend(frameon=False, ncol=len(ml), loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "mae_relative.png"), dpi=180)
    plt.close(fig)

    # ---- 圖 3：ramp 關鍵放置決策（原主機的估計負載 vs 85% 門檻）
    events = []
    for f in sorted(glob.glob(os.path.join(args.base, "sim", "stress_ramp_seed_*", "load-prev", "replay.json"))):
        case = f.split(os.sep)[-3]
        hs = pd.read_csv(os.path.join(os.path.dirname(f), "host_slots.csv"))
        for p in json.load(open(f, encoding="utf-8"))["placements"]:
            h, t = p.get("hostId"), p.get("arrivalSlot", p.get("slot"))
            row = hs[(hs.host_id == h) & (hs.time_slot == t)]
            if len(row) and row.high_load.iloc[0] == 1:
                events.append((case, p["vmId"], t, h, float(row.actual_cpu_mips.iloc[0])))
    if events:
        fig, axes = plt.subplots(1, len(events), figsize=(3.2 * len(events), 3.8), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, (case, vm, t, h, actual) in zip(axes, events):
            est = {}
            for m in METHODS:
                r = json.load(open(os.path.join(args.base, "sim", case, m, "replay.json"), encoding="utf-8"))
                p = [q for q in r["placements"] if q["vmId"] == vm][0]
                c = [q for q in p["candidates"] if q["hostId"] == h][0]
                est[m] = c.get("estimatedLoadMips", np.nan)
            xs = np.arange(len(METHODS))
            # 縱軸不從 0 開始，所以用點而不是長條
            ax.scatter(xs, [est[m] for m in METHODS], s=110, color=[COL[m] for m in METHODS],
                       edgecolor="white", linewidth=2, zorder=3)
            for xx, m in zip(xs, METHODS):
                ax.text(xx + 0.15, est[m], f"{est[m]:.0f}", ha="left", va="center", fontsize=8.5, color=INK)
            ax.axhline(3400, color=INK, lw=1.4, ls="--")
            ax.axhline(actual, color="#e34948", lw=1.4)
            ax.set_ylim(3200, 3700)
            ax.set_xlim(-0.5, len(METHODS) - 0.2)
            ax.set_xticks(xs, [LAB[m].replace(" ", "\n", 1) for m in METHODS], fontsize=8)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"種子 {case.split('_')[-1]}：{vm} 在時段 {t} 到達", color=INK, fontsize=10, loc="left")
        axes[0].set_ylabel(f"放進原主機後的估計負載（MIPS）")
        fig.text(0.01, 0.01, "黑色虛線：85% 門檻（3400 MIPS），估計超過才會改選其他主機；紅線：放進原主機後的實際負載。",
                 fontsize=8.5, color=INK2)
        fig.suptitle("ramp 關鍵決策：估計超過門檻才會改選其他主機", x=0.02, ha="left", color=INK, fontsize=12)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(os.path.join(fig_dir, "ramp_decisions.png"), dpi=180)
        plt.close(fig)

    print(agg.round(3).to_string())
    print("\n圖已輸出到", fig_dir)


if __name__ == "__main__":
    main()
