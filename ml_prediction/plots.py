#!/usr/bin/env python3
"""
畫報告用的圖（讀 train.py 的輸出）：
  figures/mae_by_type.png     各類型 VM 的測試集 MAE：基準線 vs 最佳模型
  figures/example_traces.png  每類挑一台代表 VM：實際值、基準線、模型預測的曲線
  figures/tuning.png          超參數搜尋：每組設定的驗證集 MAE（和基準線比較）

用法：python plots.py --out outputs
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 參考調色盤（dataviz skill，已驗證色盲安全的前三個類別色）
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TYPES = ["stable", "periodic", "bursty"]
TYPE_ZH = {"stable": "穩定型", "periodic": "週期型", "bursty": "突發型", "all": "全部"}
LABEL = {"baseline_last_value": "基準線：沿用上一時段",
         "baseline_same_time_yesterday": "基準線：昨天同一時間",
         "ridge": "Ridge 線性迴歸", "random_forest": "隨機森林", "gbdt": "梯度提升樹"}


def setup_fonts():
    from matplotlib import font_manager
    for name in ["Noto Sans CJK TC", "Noto Sans CJK JP", "Microsoft JhengHei", "PingFang TC"]:
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "font.size": 10})


def mae_by_type(out, best):
    s = pd.read_csv(os.path.join(out, "mae_summary.csv"), index_col=0)
    methods = ["baseline_last_value", best]
    colors = [ORANGE, BLUE]
    cols = TYPES + ["all"]
    x = np.arange(len(cols))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for i, (m, c) in enumerate(zip(methods, colors)):
        vals = s.loc[m, cols].to_numpy()
        bars = ax.bar(x + (i - 0.5) * w, vals, w * 0.94, color=c, label=LABEL[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=8.5, color=INK)
    ax.set_xticks(x, [TYPE_ZH[c] for c in cols])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("MAE（使用率百分點，越低越好）")
    ax.set_title("測試集預測誤差：基準線 vs 機器學習", color=INK, loc="left", fontsize=12)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "mae_by_type.png"), dpi=180)
    plt.close(fig)


def example_traces(out, best, slots_per_day=288):
    d = pd.read_csv(os.path.join(out, "test_predictions_detail.csv"))
    d = d.dropna(subset=["actual_cpu_pct"])
    pb, pm = "pred_baseline_last_value", f"pred_{best}"
    d["e_base"] = (d[pb] - d.actual_cpu_pct).abs()
    d["e_ml"] = (d[pm] - d.actual_cpu_pct).abs()
    per_vm = d.groupby(["vm_id", "vm_type"]).agg(e_base=("e_base", "mean"), e_ml=("e_ml", "mean"),
                                                 mean=("actual_cpu_pct", "mean")).reset_index()
    per_vm["gain"] = per_vm.e_base - per_vm.e_ml
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.2), sharex=True)
    t0 = d.target_time_slot.min()
    span = min(slots_per_day // 3, d.target_time_slot.max() - t0 + 1)   # 畫前 8 小時，線才看得清楚
    for ax, t in zip(axes, TYPES):
        cand = per_vm[(per_vm.vm_type == t) & (per_vm["mean"] > 3)]
        if cand.empty:
            cand = per_vm[per_vm.vm_type == t]
        # 代表性：取改善幅度在該類中位數附近的 VM（不挑最好看的）
        vm = cand.iloc[(cand.gain - cand.gain.median()).abs().argsort().iloc[0]].vm_id
        v = d[(d.vm_id == vm) & (d.target_time_slot < t0 + span)].sort_values("target_time_slot")
        hrs = (v.target_time_slot - t0) * 5 / 60
        ax.plot(hrs, v.actual_cpu_pct, color=INK2, lw=1.6, label="實際值")
        ax.plot(hrs, v[pb], color=ORANGE, lw=1.4, label=LABEL["baseline_last_value"])
        ax.plot(hrs, v[pm], color=BLUE, lw=1.4, label=f"預測：{LABEL[best]}")
        r = per_vm[per_vm.vm_id == vm].iloc[0]
        ax.set_title(f"{TYPE_ZH[t]}（VM {vm}）　MAE：基準線 {r.e_base:.2f}，模型 {r.e_ml:.2f}",
                     color=INK, loc="left", fontsize=10.5)
        ax.set_ylabel("CPU 使用率 (%)")
    axes[0].legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.42))
    axes[-1].set_xlabel("測試期開始後的小時數")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "example_traces.png"), dpi=180)
    plt.close(fig)


def tuning(out):
    path = os.path.join(out, "tuning_trials.csv")
    if not os.path.exists(path):
        return
    t = pd.read_csv(path)
    v = pd.read_csv(os.path.join(out, "validation_mae.csv"))
    base = float(v.loc[v.model == "baseline_last_value", "mae_pct"].iloc[0])
    fams = [f for f in ["ridge", "random_forest", "gbdt"] if f in set(t.family)]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    rng = np.random.default_rng(0)
    for i, f in enumerate(fams):
        y = t.loc[t.family == f, "val_mae_pct"].to_numpy()
        x = i + rng.uniform(-0.12, 0.12, len(y))
        ax.scatter(x, y, s=46, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        k = int(np.argmin(y))
        ax.scatter([x[k]], [y[k]], s=130, facecolor="none", edgecolor=INK, linewidth=1.6, zorder=4)
        ax.text(x[k] + 0.08, y[k], f"最佳 {y[k]:.3f}", va="center", fontsize=8.5, color=INK)
    ax.axhline(base, color=ORANGE, lw=2, ls="--", zorder=2)
    ax.text(len(fams) - 0.55, base, f"基準線：沿用上一時段 {base:.3f}", ha="right", va="bottom", fontsize=8.5, color=INK)
    counts = t.family.value_counts()
    ax.set_xticks(range(len(fams)), [f"{LABEL[f]}\n（{counts[f]} 組）" for f in fams])
    ax.set_xlim(-0.5, len(fams) - 0.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("驗證集 MAE（使用率百分點）")
    ax.set_title("超參數搜尋：每個點是一組設定", color=INK, loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "tuning.png"), dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    setup_fonts()
    best = json.load(open(os.path.join(args.out, "run_info.json")))["best_model"]
    mae_by_type(args.out, best)
    example_traces(args.out, best)
    tuning(args.out)
    print("圖已輸出到", os.path.join(args.out, "figures"))


if __name__ == "__main__":
    main()
