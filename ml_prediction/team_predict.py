#!/usr/bin/env python3
"""
用 12 格模型，為 B 格式的一組測資（hosts.csv / vms.csv / workload.csv）產生預測 CSV，
直接給 A 的模擬器（run.ps1 -Policy load-ml -Predictions <csv>）使用。

輸出只有三欄：vm_id,target_time_slot,predicted_cpu_mips
涵蓋每台 VM 的 [start_slot, end_slot)，每筆只用該 VM 的 t-12 … t-1。

用法：
    python team_predict.py --model outputs12/models/azure_delta.joblib \
        --data <repo>/B_VM測資/data/azure_v2_50vm --out pred.csv
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd

import cml12 as F


def predict_case(bundle, folder):
    vms, series = F.load_team_case(folder)
    meta, W, actual_pct = F.team_windows(vms, series, targets_mode="lifetime")
    pct = F.predict_pct(bundle, F.features_from_windows(W))
    meta["predicted_cpu_mips"] = np.round(pct / 100 * meta["capacity"], 3)
    meta["actual_cpu_mips"] = actual_pct / 100 * meta["capacity"]
    meta["prev_cpu_mips"] = W[:, -1] / 100 * meta["capacity"]
    return meta


def leakage_check(bundle, folder, n=10, seed=0):
    """抽 n 筆，把該 VM 在目標時段之後（含）的值改成亂數，確認預測不變。"""
    vms, series = F.load_team_case(folder)
    meta, W, _ = F.team_windows(vms, series, "lifetime")
    base = F.predict_pct(bundle, F.features_from_windows(W))
    rng = np.random.default_rng(seed)
    worst = 0.0
    for i in rng.choice(len(meta), size=min(n, len(meta)), replace=False):
        vm, t = meta.vm_id[i], meta.target_time_slot[i]
        s2 = {k: dict(v) for k, v in series.items()}
        cap = float(vms.loc[vms.vm_id == vm, "capacity"].iloc[0])
        for k in list(s2[vm]):
            if k >= t:
                s2[vm][k] = rng.uniform(0, cap)
        m2, W2, _ = F.team_windows(vms, s2, "lifetime")
        j = np.where((m2.vm_id == vm) & (m2.target_time_slot == t))[0][0]
        p2 = F.predict_pct(bundle, F.features_from_windows(W2[j:j + 1]))[0]
        worst = max(worst, abs(p2 - base[i]))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    bundle = joblib.load(args.model)
    meta = predict_case(bundle, args.data)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    meta[["vm_id", "target_time_slot", "predicted_cpu_mips"]].to_csv(args.out, index=False, lineterminator="\n")
    print(f"已寫入 {args.out}：{len(meta)} 筆（模型 {bundle['model_name']}/{bundle['target']}）")


if __name__ == "__main__":
    main()
