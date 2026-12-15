#!/usr/bin/env python3
"""
把通用模型（models/universal_v2.joblib）加進 c_compare 的 20 組測資比較。

對 c_compare/cases.csv 的每組測資：
  1. 用 predict_universal.py 的邏輯產生 predictions/<case>/univ_ml.csv
  2. cases.csv 新增 univ_ml 欄（run_compare.ps1 會自動多跑 ml-univ 這個方法）
  3. mae.csv 新增 method=univ_ml 的列（欄位與既有列相同：n, mae_all, mae_arrival, under_rate）
  4. mae_summary.csv 新增 univ_ml 欄

用法（ml_prediction 資料夾）：
  python add_universal_compare.py --repo .. --model models/universal_v2.joblib
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd

import predict_universal as PU


def group(c):
    if c.startswith("peak_case"): return "azure_peak_holdout"
    if c.startswith("stress_ramp"): return "stress_ramp"
    if c.startswith("stress_sudden"): return "stress_sudden"
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model", default="models/universal_v2.joblib")
    args = ap.parse_args()
    repo = os.path.abspath(args.repo)
    base = os.path.join(repo, "ml_prediction", "c_compare")
    bundle = joblib.load(args.model)
    cases = pd.read_csv(os.path.join(base, "cases.csv"))
    mae = pd.read_csv(os.path.join(base, "mae.csv"))
    mae = mae[mae.method != "univ_ml"]
    rows, paths = [], []
    for c in cases.itertuples():
        folder = os.path.join(repo, c.data)
        df, _, _ = PU.predict(bundle, folder)
        assert df.predicted_cpu_mips.notna().all(), c.case
        out = os.path.join(base, "predictions", c.case, "univ_ml.csv")
        df.to_csv(out, index=False, lineterminator="\n")
        paths.append(os.path.relpath(out, repo).replace(os.sep, "/"))
        a = pd.read_csv(os.path.join(folder, "workload.csv"))
        d = df.merge(a, left_on=["vm_id", "target_time_slot"], right_on=["vm_id", "time_slot"])
        assert len(d) == len(df), c.case
        vms = pd.read_csv(os.path.join(folder, "vms.csv"))
        arrive = set(zip(vms.vm_id, vms.start_slot))
        err = d.predicted_cpu_mips - d.actual_cpu_mips
        at = np.array([(v, t) in arrive for v, t in zip(d.vm_id, d.target_time_slot)])
        n_old = mae[(mae.case == c.case) & (mae.method == "load_prev")].n.iloc[0]
        assert n_old == len(d), f"{c.case}: 筆數 {len(d)} 與既有 {n_old} 不同"
        rows.append(dict(case=c.case, method="univ_ml", n=len(d), mae_all=err.abs().mean(),
                         mae_arrival=err[at].abs().mean(), under_rate=(err < 0).mean()))
        print(f"{c.case}: {len(d)} 筆，MAE {err.abs().mean():.2f}", flush=True)
    cases["univ_ml"] = paths
    cases.to_csv(os.path.join(base, "cases.csv"), index=False, lineterminator="\n")
    mae = pd.concat([mae, pd.DataFrame(rows)], ignore_index=True)
    mae.to_csv(os.path.join(base, "mae.csv"), index=False)
    mae["group"] = mae.case.map(group)
    s = mae.assign(w=mae.mae_all * mae.n).groupby(["group", "method"]).agg(n=("n", "sum"), w=("w", "sum"))
    s = (s.w / s.n).unstack("method")[["load_prev", "multiscale", "ours_delta", "ours_level", "univ_ml"]].round(2)
    s.to_csv(os.path.join(base, "mae_summary.csv"))
    print("\n全執行期 MAE（MIPS）\n" + s.to_string())


if __name__ == "__main__":
    main()
