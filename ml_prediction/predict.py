#!/usr/bin/env python3
"""
用訓練好的模型（outputs/model.joblib）產生交給 D 的預測 CSV。

每一筆預測只使用目標時段之前的資料（check_predictions.py 會實際驗證）。
預設產生測試期間（模型沒看過的最後 2 天）的預測。

用法：
    python predict.py --cpu azure_subset/cpu_readings.csv --vms azure_subset/vms.csv \
                      --model outputs/model.joblib --out outputs/predictions.csv
    # 指定範圍：--from-slot 1440 --to-slot 2016

輸出欄位：
    vm_id, target_time_slot, predicted_cpu_mips   ← HackMD 約定給 D 的三欄
    baseline_cpu_mips   「沿用上一時段」的值（D 的對照策略可直接用，確保兩邊資料一致）
    conservative_cpu_mips  max(模型預測, 上一時段)：高負載時低估較少的保守版本（見 analyze.py）
    actual_cpu_mips     實際值（只供 E 分析，模擬時不可拿來做決策）
    vm_capacity_mips    VM 容量（核心數 × MIPS_PER_CORE）
    source              ml = 模型預測；fallback = 歷史不足時改用上一時段的值
"""
import argparse

import joblib
import numpy as np
import pandas as pd

import cml_common as C


def predict_slots(bundle, data, slots):
    daily = bundle["daily"]
    types = bundle["vm_types"].set_index("vm_id").loc[data["vm_ids"]].reset_index()
    X, vi, si = C.build_features(data, types, slots, daily)
    base = X[:, bundle["feature_names"].index("lag_1")]
    out = bundle["model"].predict(X)
    # delta 模型輸出的是「比上一格多多少」，要加回上一格；舊模型（沒有 target 欄位）視為 level
    pred = np.clip(base + out if bundle.get("target", "level") == "delta" else out, 0, 100)
    # 最近 K_LAGS 格完全沒有實際觀測值（全是補值）→ 不信任模型，改用上一時段
    obs = data["observed"]
    recent = np.stack([obs[vi, si - j] for j in range(1, C.K_LAGS + 1)], 1).any(1)
    source = np.where(recent, "ml", "fallback")
    pred = np.where(recent, pred, base)
    return pred, base, vi, si, source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", default="azure_subset/cpu_readings.csv")
    ap.add_argument("--vms", default="azure_subset/vms.csv")
    ap.add_argument("--model", default="outputs/model.joblib")
    ap.add_argument("--out", default="outputs/predictions.csv")
    ap.add_argument("--from-slot", type=int, default=None, help="預設為測試期起點")
    ap.add_argument("--to-slot", type=int, default=None, help="不含；預設為資料最後一格 +1")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    C.MIPS_PER_CORE = bundle["mips_per_core"]   # 和訓練時一致
    data = C.load_data(args.cpu, args.vms)
    lo = args.from_slot if args.from_slot is not None else bundle["split"]["test_start"]
    hi = args.to_slot if args.to_slot is not None else data["n_slots"]
    lo = max(lo, C.min_target_slot(bundle["daily"]))
    slots = np.arange(lo, hi)

    pred, base, vi, si, source = predict_slots(bundle, data, slots)
    cap = C.capacity_mips(data["vms"])[vi]
    actual = data["avg"][vi, si]
    out = pd.DataFrame(dict(
        vm_id=data["vm_ids"][vi],
        target_time_slot=si,
        predicted_cpu_mips=np.round(pred / 100 * cap, 2),
        baseline_cpu_mips=np.round(base / 100 * cap, 2),
        conservative_cpu_mips=np.round(np.maximum(pred, base) / 100 * cap, 2),
        actual_cpu_mips=np.round(actual / 100 * cap, 2),
        vm_capacity_mips=cap,
        source=source,
    )).sort_values(["target_time_slot", "vm_id"])
    out.to_csv(args.out, index=False)
    print(f"已寫入 {args.out}：{len(out):,} 筆，時段 {lo}–{hi - 1}，"
          f"模型 {bundle['model_name']}，fallback {int((source == 'fallback').sum())} 筆")


if __name__ == "__main__":
    main()
