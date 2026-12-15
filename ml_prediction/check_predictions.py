#!/usr/bin/env python3
"""
交給 D 之前的檢查：
  1. 覆蓋率：每台 VM 在每個目標時段都剛好有一筆預測
  2. 數值：沒有 NaN、沒有負值、不超過 VM 容量
  3. 時間對齊：重新計算抽樣幾筆，確認和 CSV 一致
  4. 資料洩漏：把目標時段「之後（含）」的資料全部換成亂數，重算預測；
     若預測完全不變，就證明預測只用到了目標時段之前的資料

用法：
    python check_predictions.py --pred outputs/predictions.csv --model outputs/model.joblib
"""
import argparse
import copy

import joblib
import numpy as np
import pandas as pd

import cml_common as C
from predict import predict_slots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", default="azure_subset/cpu_readings.csv")
    ap.add_argument("--vms", default="azure_subset/vms.csv")
    ap.add_argument("--model", default="outputs/model.joblib")
    ap.add_argument("--pred", default="outputs/predictions.csv")
    ap.add_argument("--n-leak-slots", type=int, default=5)
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    C.MIPS_PER_CORE = bundle["mips_per_core"]   # 和訓練時一致
    data = C.load_data(args.cpu, args.vms)
    df = pd.read_csv(args.pred)
    ok = True

    # 1. 覆蓋率
    slots = np.sort(df.target_time_slot.unique())
    expect = len(data["vm_ids"]) * len(slots)
    dup = df.duplicated(["vm_id", "target_time_slot"]).sum()
    contiguous = (np.diff(slots) == 1).all()
    print(f"[覆蓋率] {len(df):,} 筆 / 預期 {expect:,}；重複 {dup}；時段連續={contiguous}；"
          f"範圍 {slots.min()}–{slots.max()}")
    ok &= (len(df) == expect) and dup == 0 and contiguous

    # 2. 數值
    bad_nan = df.predicted_cpu_mips.isna().sum()
    bad_neg = (df.predicted_cpu_mips < 0).sum()
    bad_cap = (df.predicted_cpu_mips > df.vm_capacity_mips + 1e-6).sum()
    print(f"[數值]   NaN {bad_nan}；負值 {bad_neg}；超過容量 {bad_cap}")
    ok &= bad_nan == 0 and bad_neg == 0 and bad_cap == 0

    # 3. 時間對齊：抽 3 個時段重算
    rng = np.random.default_rng(0)
    sample = rng.choice(slots, size=min(3, len(slots)), replace=False)
    pred, _, vi, si, _ = predict_slots(bundle, data, sample)
    cap = C.capacity_mips(data["vms"])[vi]
    re = pd.DataFrame(dict(vm_id=data["vm_ids"][vi], target_time_slot=si, re=np.round(pred / 100 * cap, 2)))
    m = re.merge(df, on=["vm_id", "target_time_slot"])
    diff = np.abs(m.re - m.predicted_cpu_mips).max()
    print(f"[對齊]   抽樣時段 {sorted(sample.tolist())} 重算最大差異 {diff:.4f} MIPS")
    ok &= diff < 0.02

    # 4. 資料洩漏
    leak_slots = rng.choice(slots, size=min(args.n_leak_slots, len(slots)), replace=False)
    max_diff = 0.0
    for s in leak_slots:
        orig, *_ = predict_slots(bundle, data, np.array([s]))
        d2 = copy.deepcopy(data)
        noise = rng.uniform(0, 100, d2["avg"][:, s:].shape)
        d2["avg"][:, s:] = noise
        d2["avg_f"] = C._ffill(d2["avg"])
        d2["max_f"][:, s:] = noise
        d2["observed"][:, s:] = True
        pert, *_ = predict_slots(bundle, d2, np.array([s]))
        max_diff = max(max_diff, float(np.abs(orig - pert).max()))
    print(f"[洩漏]   抽樣時段 {sorted(leak_slots.tolist())}：把目標時段之後的資料換成亂數，"
          f"預測最大變化 {max_diff:.6f}（應為 0）")
    ok &= max_diff < 1e-9

    print("\n全部通過 ✅" if ok else "\n有檢查未通過 ❌")


if __name__ == "__main__":
    main()
