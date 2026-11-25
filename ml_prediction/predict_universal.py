#!/usr/bin/env python3
"""
用通用模型（models/universal_v2.joblib）對任一份 B 格式測資產生 D 要的預測檔。

輸入：B 格式資料夾（hosts.csv、vms.csv、workload.csv；每台 VM 有 12 格到達前歷史）
輸出：vm_id,target_time_slot,predicted_cpu_mips（涵蓋每台 VM 的 [start_slot, end_slot)）
每一格只用該 VM 的 t−12 … t−1，不需要知道 VM 屬於哪一類。

用法：
  python predict_universal.py --data ../B_VM測資/data/azure_v2_5vm --out pred.csv
  python predict_universal.py --data <資料夾> --out pred.csv --model models/universal_v2.joblib --check
"""
import argparse

import joblib
import numpy as np
import pandas as pd

import univ as U


def predict(bundle, folder):
    fn = U.make_predict_fn(bundle["model"], bundle["features"])
    vms, M = U.case_matrix(folder)
    P = U.preds_matrix(fn, M, 0, M.shape[1])["ml"]
    rows = []
    for i, v in enumerate(vms.itertuples()):
        for t in range(int(v.start_slot), int(v.end_slot)):
            rows.append((v.vm_id, t, round(P[i, t] / 100 * v.capacity, 3)))
    return pd.DataFrame(rows, columns=["vm_id", "target_time_slot", "predicted_cpu_mips"]), vms, M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="models/universal_v2.joblib")
    ap.add_argument("--check", action="store_true", help="另外印出與「沿用上一格」的 MAE 比較")
    args = ap.parse_args()
    bundle = joblib.load(args.model)
    df, vms, M = predict(bundle, args.data)
    if df.predicted_cpu_mips.isna().any():
        raise SystemExit("有 VM 缺少完整的 12 格歷史，無法預測")
    df.to_csv(args.out, index=False, lineterminator="\n")
    print(f"寫出 {len(df)} 筆預測 → {args.out}")
    if args.check:
        a = pd.read_csv(f"{args.data}/workload.csv")
        m = df.merge(a, left_on=["vm_id", "target_time_slot"], right_on=["vm_id", "time_slot"])
        prev = a.assign(time_slot=a.time_slot + 1).rename(columns={"actual_cpu_mips": "prev"})
        m = m.merge(prev, on=["vm_id", "time_slot"])
        ml = (m.predicted_cpu_mips - m.actual_cpu_mips).abs().mean()
        pv = (m.prev - m.actual_cpu_mips).abs().mean()
        print(f"MAE：通用模型 {ml:.3f}，上一格 {pv:.3f}，改善 {(pv - ml) / pv * 100:+.2f}%（{len(m)} 筆）")


if __name__ == "__main__":
    main()
