#!/usr/bin/env python3
"""
重做同學的三張圖（Azure / Periodic / Steady / Stress-Ramp / Stress-Sudden），ML 換成我們的 12 格模型。

測試資料與同學相同：azure_v2_5vm，以及各合成情境的種子 11。
為了不讓模型看過測試資料：
  合成情境：用同情境的種子 22 訓練、33 驗證，在 level / delta × 三種模型中挑最佳，
            最後以 22 + 33 重新訓練，再預測種子 11
  Azure    ：用我們的 Azure 500 台 level 模型（models/azure_level.joblib，已排除與 B 測資重複的 VM）

輸出（repo 的 ml_prediction/c_charts/）：
  predictions/<workload>/ours.csv         給模擬器
  cases.csv                               給 run_compare.ps1 -CasesFile
  mae.csv                                 圖 2、圖 3 的數字

用法：python make_chart_predictions.py --repo <repo> --models outputs12/models
"""
import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd

import cml12 as F
import team_predict as T
from train import build_model, metrics, sample_configs
from train12_stress import load_examples

WORKLOADS = [  # (圖上名稱, B 資料夾相對路徑樣板)
    ("Azure", "azure_v2_5vm"),
    ("Periodic", "periodic/seed_{s}"),
    ("Steady", "steady/seed_{s}"),
    ("Stress-Ramp", "stress/ramp/seed_{s}"),
    ("Stress-Sudden", "stress/sudden/seed_{s}"),
]


def fit_best(train_dirs, val_dir, seed=42):
    """在驗證種子上，從 level / delta × 三種模型中挑 MAE 最低者，再用訓練 + 驗證種子重新訓練。"""
    Xtr, ytr = load_examples(train_dirs)
    Xva, yva = load_examples([val_dir])
    cap = lambda y: np.full(len(y), 100.0)
    best = None
    for target in ["level", "delta"]:
        rng = np.random.default_rng(seed)
        for family, n in [("ridge", 5), ("gbdt", 12), ("random_forest", 8)]:
            for params in sample_configs(family, n, rng):
                m = build_model(family, params, seed)
                m.fit(Xtr, ytr - Xtr[:, F.LAG1] if target == "delta" else ytr)
                out = m.predict(Xva)
                p = np.clip(Xva[:, F.LAG1] + out if target == "delta" else out, 0, 100)
                r = metrics(yva, p, cap(yva))
                if best is None or r["mae_pct"] < best[0]:
                    best = (r["mae_pct"], target, family, params)
    _, target, family, params = best
    Xall, yall = load_examples(train_dirs + [val_dir])
    m = build_model(family, params, seed)
    m.fit(Xall, yall - Xall[:, F.LAG1] if target == "delta" else yall)
    return dict(model=m, model_name=family, params=params, target=target, window=F.WINDOW)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--models", default="outputs12/models")
    args = ap.parse_args()
    repo = os.path.abspath(args.repo)
    B = os.path.join(repo, "B_VM測資", "data")
    OUT = os.path.join(repo, "ml_prediction", "c_charts")
    rows, cases, chosen = [], [], {}
    for name, tmpl in WORKLOADS:
        test_dir = os.path.join(B, tmpl.format(s=11))
        if name == "Azure":
            bundle = joblib.load(os.path.join(args.models, "azure_level.joblib"))
            src = "Azure 500 台 × 7 天"
        else:
            bundle = fit_best([os.path.join(B, tmpl.format(s=22))], os.path.join(B, tmpl.format(s=33)))
            src = "種子 22、33"
        chosen[name] = dict(model=bundle["model_name"], target=bundle["target"], params=bundle["params"], trained_on=src)
        meta = T.predict_case(bundle, test_dir)
        assert T.leakage_check(bundle, test_dir, n=5) < 1e-9
        pdir = os.path.join(OUT, "predictions", name)
        os.makedirs(pdir, exist_ok=True)
        meta[["vm_id", "target_time_slot", "predicted_cpu_mips"]].to_csv(
            os.path.join(pdir, "ours.csv"), index=False, lineterminator="\n")
        ml = (meta.predicted_cpu_mips - meta.actual_cpu_mips).abs().mean()
        prev = (meta.prev_cpu_mips - meta.actual_cpu_mips).abs().mean()
        rows.append(dict(workload=name, ml_mae=round(ml, 3), previous_slot_mae=round(prev, 3),
                         ml_improvement_percent=round((prev - ml) / prev * 100, 2), evaluated_records=len(meta),
                         model=bundle["model_name"], target=bundle["target"], trained_on=src))
        cases.append(dict(case=name, data=os.path.relpath(test_dir, repo),
                          ours=os.path.relpath(os.path.join(pdir, "ours.csv"), repo)))
        print(f"{name:14s} ML {ml:8.3f}  上一格 {prev:8.3f}  改善 {(prev - ml) / prev * 100:6.2f}%  ({bundle['model_name']}/{bundle['target']}, {src})")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "mae.csv"), index=False)
    pd.DataFrame(cases).to_csv(os.path.join(OUT, "cases.csv"), index=False, lineterminator="\n")
    json.dump(chosen, open(os.path.join(OUT, "models_used.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
