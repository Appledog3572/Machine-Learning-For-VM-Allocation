#!/usr/bin/env python3
"""
產生全組比較實驗需要的所有預測 CSV，並計算 MAE。

對每組測資產生三種預測：
  ours_delta  我們的 12 格模型（預測變化量）
  ours_level  我們的 12 格模型（直接預測數值）
  multiscale  同學的 tools/ml_predictions.py --model multiscale（照他文件中的訓練資料重新產生）
「沿用上一時段」由模擬器的 load-prev 策略提供，不需要 CSV。

測資與訓練資料：
  azure_v2_5vm         我們：Azure 500 台模型   同學：以 azure_v2_50vm 訓練
  azure_v2_50vm        我們：Azure 500 台模型   同學：以 azure_v2_5vm 訓練
  peak_case_01 … 12    我們：Azure 500 台模型   同學：以 azure_v2_50vm 訓練
  stress_<ramp|sudden>_seed_<44|55|66>
                       我們與同學：都以同情境種子 11、22、33 訓練

輸出（全部在 repo 的 ml_prediction/c_compare/ 底下）：
  data/stress/<情境>/seed_<種子>/     測試種子的三個 CSV（B 的 generate.py 產生）
  predictions/<測資>/<方法>.csv
  cases.csv                           run_compare.ps1 要跑的清單
  mae.csv                             每組測資 × 方法的 MAE（全執行期 / 到達時段）

用法：
    python make_team_comparison.py --repo <repo 根目錄> --models outputs12/models --gen <generate.py 輸出>
"""
import argparse
import os
import shutil
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

import team_predict as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--models", default="outputs12/models")
    ap.add_argument("--gen", required=True, help="generate.py --stress --seeds 44 55 66 的輸出資料夾")
    args = ap.parse_args()
    repo = os.path.abspath(args.repo)
    B = os.path.join(repo, "B_VM測資", "data")
    OUT = os.path.join(repo, "ml_prediction", "c_compare")
    rel = lambda p: os.path.relpath(p, repo)

    # ---- 測資清單：(名稱, 資料夾, 我們的模型前綴, 同學的訓練資料)
    cases = [("azure_v2_5vm", os.path.join(B, "azure_v2_5vm"), "azure", [os.path.join(B, "azure_v2_50vm")]),
             ("azure_v2_50vm", os.path.join(B, "azure_v2_50vm"), "azure", [os.path.join(B, "azure_v2_5vm")])]
    for i in range(1, 13):
        cases.append((f"peak_case_{i:02d}", os.path.join(B, "azure_v2_peak_holdout", f"case_{i:02d}"), "azure",
                      [os.path.join(B, "azure_v2_50vm")]))
    for scen in ["ramp", "sudden"]:
        for s in [44, 55, 66]:
            dst = os.path.join(OUT, "data", "stress", scen, f"seed_{s}")
            shutil.copytree(os.path.join(args.gen, "stress", scen, f"seed_{s}"), dst, dirs_exist_ok=True)
            train = [os.path.join(B, "stress", scen, f"seed_{t}") for t in (11, 22, 33)]
            cases.append((f"stress_{scen}_seed_{s}", dst, f"stress_{scen}", train))

    models = {}
    rows, case_rows = [], []
    for name, folder, prefix, cm_train in cases:
        pdir = os.path.join(OUT, "predictions", name)
        os.makedirs(pdir, exist_ok=True)
        preds = {}
        for target in ["delta", "level"]:
            key = f"{prefix}_{target}"
            if key not in models:
                models[key] = joblib.load(os.path.join(args.models, f"{key}.joblib"))
            meta = T.predict_case(models[key], folder)
            out = os.path.join(pdir, f"ours_{target}.csv")
            meta[["vm_id", "target_time_slot", "predicted_cpu_mips"]].to_csv(out, index=False, lineterminator="\n")
            leak = T.leakage_check(models[key], folder, n=5)
            assert leak < 1e-9, f"{name} {target} 洩漏檢查失敗 {leak}"
            preds[f"ours_{target}"] = meta
        # 同學的 multiscale（用他的程式原封不動產生）
        out = os.path.join(pdir, "multiscale.csv")
        subprocess.run([sys.executable, "-I", os.path.join(repo, "tools", "ml_predictions.py"), folder, out,
                        "--model", "multiscale", "--train", *cm_train], check=True, capture_output=True)
        cm = pd.read_csv(out)
        base = preds["ours_delta"][["vm_id", "target_time_slot", "actual_cpu_mips", "prev_cpu_mips"]]
        cm = base.merge(cm, on=["vm_id", "target_time_slot"], how="left")
        assert cm.predicted_cpu_mips.notna().all(), f"{name} multiscale 缺列"
        preds["multiscale"] = cm

        vms = pd.read_csv(os.path.join(folder, "vms.csv"))
        arrive = set(zip(vms.vm_id, vms.start_slot))
        for method, m in [("load_prev", None)] + list(preds.items()):
            d = preds["ours_delta"] if m is None else m
            p = d.prev_cpu_mips if m is None else d.predicted_cpu_mips
            err = (p - d.actual_cpu_mips)
            at = np.array([(v, t) in arrive for v, t in zip(d.vm_id, d.target_time_slot)])
            rows.append(dict(case=name, method=method, n=len(d), mae_all=err.abs().mean(),
                             mae_arrival=err[at].abs().mean(), under_rate=(err < 0).mean()))
        case_rows.append(dict(case=name, data=rel(folder),
                              ours_delta=rel(os.path.join(pdir, "ours_delta.csv")),
                              ours_level=rel(os.path.join(pdir, "ours_level.csv")),
                              multiscale=rel(os.path.join(pdir, "multiscale.csv"))))
        print(f"{name}: 完成（{len(preds['ours_delta'])} 筆）", flush=True)

    pd.DataFrame(case_rows).to_csv(os.path.join(OUT, "cases.csv"), index=False, lineterminator="\n")
    mae = pd.DataFrame(rows)
    mae.to_csv(os.path.join(OUT, "mae.csv"), index=False)

    # 彙總：peak 12 組、stress 各 3 種子合併（以筆數加權）
    def group(c):
        if c.startswith("peak_case"): return "azure_peak_holdout"
        if c.startswith("stress_ramp"): return "stress_ramp"
        if c.startswith("stress_sudden"): return "stress_sudden"
        return c
    mae["group"] = mae.case.map(group)
    summ = mae.assign(w=mae.mae_all * mae.n).groupby(["group", "method"]).agg(n=("n", "sum"), w=("w", "sum"))
    summ["mae_all"] = summ.w / summ.n
    summ = summ.mae_all.unstack("method")[["load_prev", "multiscale", "ours_delta", "ours_level"]].round(2)
    summ.to_csv(os.path.join(OUT, "mae_summary.csv"))
    print("\n全執行期 MAE（MIPS）\n", summ.to_string())


if __name__ == "__main__":
    main()
