#!/usr/bin/env python3
"""
訓練後的補充分析（讀 outputs/test_predictions_detail.csv）：
  1. 高負載時段的誤差：只看實際使用率 >= 50%、>= 80% 的樣本
     （D 用 85% 當高負載門檻，高負載時預測得準不準最關鍵）
  2. 保守估計 = max(模型預測, 上一時段)：檢查能否降低高負載時的低估
  3. 每台 VM 的勝率：模型的 MAE 比基準線低的 VM 比例

用法：python analyze.py --out outputs
輸出：outputs/mae_high_load.csv、outputs/vm_win_rate.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    best = json.load(open(os.path.join(args.out, "run_info.json"), encoding="utf-8"))["best_model"]
    d = pd.read_csv(os.path.join(args.out, "test_predictions_detail.csv")).dropna(subset=["actual_cpu_pct"])
    d["pred_conservative"] = np.maximum(d[f"pred_{best}"], d["pred_baseline_last_value"])

    methods = {"baseline_last_value": "pred_baseline_last_value", best: f"pred_{best}",
               f"conservative_max({best},last_value)": "pred_conservative"}
    rows = []
    for subset, mask in [("all", np.ones(len(d), bool)),
                         ("actual>=50%", d.actual_cpu_pct >= 50),
                         ("actual>=80%", d.actual_cpu_pct >= 80)]:
        s = d[mask]
        for name, col in methods.items():
            e = s[col] - s.actual_cpu_pct
            rows.append(dict(subset=subset, n=len(s), method=name, mae_pct=round(e.abs().mean(), 3),
                             under_rate=round((e < 0).mean(), 3),
                             mean_under_pct=round((-e[e < 0]).mean(), 3) if (e < 0).any() else 0.0))
    hl = pd.DataFrame(rows)
    hl.to_csv(os.path.join(args.out, "mae_high_load.csv"), index=False)
    print(hl.to_string(index=False))

    g = d.assign(e_base=(d.pred_baseline_last_value - d.actual_cpu_pct).abs(),
                 e_model=(d[f"pred_{best}"] - d.actual_cpu_pct).abs()).groupby(["vm_id", "vm_type"])
    g = g[["e_base", "e_model"]].mean().reset_index()
    g["model_wins"] = g.e_model < g.e_base
    g.to_csv(os.path.join(args.out, "vm_win_rate.csv"), index=False)
    print("\n模型贏基準線的 VM 比例：", g.groupby("vm_type").model_wins.mean().round(3).to_dict(),
          "全部", round(g.model_wins.mean(), 3))


if __name__ == "__main__":
    main()
