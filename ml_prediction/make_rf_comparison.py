#!/usr/bin/env python3
"""
全部改用隨機森林（RF）：「各負載分開訓練」vs「一個通用模型」。

測試資料與三張圖相同：azure_v2_5vm，以及 Periodic / Steady / Stress-Ramp / Stress-Sudden 的種子 11。

A. 各負載分開訓練（rf_split）
   合成負載：種子 22 訓練、33 驗證，RF 8 組超參數 × level/delta 挑最佳，再用 22 + 33 重訓
   Azure   ：沿用 models/azure_level.joblib（本來就是 RF，level 由驗證集選出）

B. 通用模型（一個 RF 負責五種負載）
   挑選階段：訓練 = Azure 第 1–4 天 + 四種合成負載的種子 22
             驗證 = Azure 第 5 天   + 四種合成負載的種子 33
             評分 = 五種來源各自「模型 MAE / 上一格 MAE」的平均（避免 Azure 樣本數大而主導）
   兩種加權：natural  = 每筆樣本權重相同（Azure 約 100 萬筆，合成每種只有約 400 筆）
             balanced = 五種來源的總權重相同
   每種加權各自用驗證挑 level/delta，再用 Azure 全部 7 天 + 種子 22、33 重訓
   超參數沿用 Azure 調參結果（n_estimators 80, min_samples_leaf 5, max_features 0.3, max_samples 0.5）

輸出（repo 的 ml_prediction/c_charts/）：
   predictions/<workload>/rf_split.csv、rf_universal.csv、rf_universal_bal.csv
   cases.csv（新增三欄）、mae_rf.csv、rf_selection.csv、models_rf.json

用法：python make_rf_comparison.py --repo <repo> --models outputs12/models --exclude-ids b_azure_ids.txt
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd

import cml_common as C
import cml12 as F
import team_predict as T
from train import build_model, sample_configs
from train12_stress import load_examples

SPD = C.SLOTS_PER_DAY
SYN = [("Periodic", "periodic"), ("Steady", "steady"), ("Stress-Ramp", "stress/ramp"), ("Stress-Sudden", "stress/sudden")]
RF_PARAMS = dict(n_estimators=80, min_samples_leaf=5, max_features=0.3, max_samples=0.5)


def to_t(X, y, target):
    return y - X[:, F.LAG1] if target == "delta" else y


def from_o(X, out, target):
    return np.clip(X[:, F.LAG1] + out if target == "delta" else out, 0, 100)


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def fit_split_rf(train_dir, val_dir, seed=42, n=8):
    Xtr, ytr = load_examples([train_dir])
    Xva, yva = load_examples([val_dir])
    best = None
    for target in ["level", "delta"]:
        rng = np.random.default_rng(seed)
        for params in sample_configs("random_forest", n, rng):
            m = build_model("random_forest", params, seed).fit(Xtr, to_t(Xtr, ytr, target))
            r = mae(yva, from_o(Xva, m.predict(Xva), target))
            if best is None or r < best[0]:
                best = (r, target, params)
    _, target, params = best
    Xall, yall = load_examples([train_dir, val_dir])
    m = build_model("random_forest", params, seed).fit(Xall, to_t(Xall, yall, target))
    return dict(model=m, model_name="random_forest", params=params, target=target, window=F.WINDOW), best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--models", default="outputs12/models")
    ap.add_argument("--cpu", default="azure_subset/cpu_readings.csv")
    ap.add_argument("--vms", default="azure_subset/vms.csv")
    ap.add_argument("--exclude-ids", default="b_azure_ids.txt")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    t0 = time.time()
    repo = os.path.abspath(args.repo)
    B = os.path.join(repo, "B_VM測資", "data")
    OUT = os.path.join(repo, "ml_prediction", "c_charts")
    syn_dir = lambda sub, s: os.path.join(B, sub, f"seed_{s}")
    tests = {"Azure": os.path.join(B, "azure_v2_5vm")}
    tests.update({name: syn_dir(sub, 11) for name, sub in SYN})
    bundles = {k: {} for k in ["rf_split", "rf_universal", "rf_universal_bal"]}
    info = {k: {} for k in bundles}

    # ---------- A. 各負載分開訓練 ----------
    az = joblib.load(os.path.join(args.models, "azure_level.joblib"))
    bundles["rf_split"]["Azure"] = az
    info["rf_split"]["Azure"] = dict(target=az["target"], params=az["params"], trained_on="Azure 500 台 × 7 天")
    for name, sub in SYN:
        b, v = fit_split_rf(syn_dir(sub, 22), syn_dir(sub, 33), args.seed)
        bundles["rf_split"][name] = b
        info["rf_split"][name] = dict(target=b["target"], params=b["params"], val_mae_pct=round(v, 4),
                                      trained_on="同負載種子 22、33")
        print(f"[分開] {name:14s} {b['target']:5s} 驗證 MAE {v:.3f} {b['params']}", flush=True)

    # ---------- B. 通用模型 ----------
    data = C.load_data(args.cpu, args.vms)
    ids = {l.strip() for l in open(args.exclude_ids, encoding="utf-8") if l.strip()}
    keep = ~data["vms"]["orig_vmid"].isin(ids).to_numpy()
    U, A = data["avg_f"][keep], data["avg"][keep]
    S = U.shape[1]

    def az_xy(lo, hi):
        X, vi, si = F.windows_from_matrix(U, np.arange(lo, hi))
        y = A[vi, si]
        ok = ~np.isnan(y)
        return X[ok], y[ok]

    def pool(parts):
        Xs, ys, src = [], [], []
        for k, (X, y) in parts.items():
            Xs.append(X); ys.append(y); src += [k] * len(y)
        return np.vstack(Xs), np.concatenate(ys), np.array(src)

    def weights(src, mode):
        if mode == "natural":
            return None
        names, cnt = np.unique(src, return_counts=True)
        per = dict(zip(names, len(src) / (len(names) * cnt)))
        return np.array([per[s] for s in src])

    tr = {"Azure": az_xy(F.WINDOW, 4 * SPD)}
    va = {"Azure": az_xy(4 * SPD, 5 * SPD)}
    for name, sub in SYN:
        tr[name] = load_examples([syn_dir(sub, 22)])
        va[name] = load_examples([syn_dir(sub, 33)])
    Xtr, ytr, str_ = pool(tr)
    print(f"[通用] 挑選階段訓練 {len(ytr):,} 筆：" + "、".join(f"{k} {len(v[1]):,}" for k, v in tr.items()), flush=True)

    sel_rows = []
    for mode in ["natural", "balanced"]:
        for target in ["level", "delta"]:
            t1 = time.time()
            m = build_model("random_forest", RF_PARAMS, args.seed)
            m.fit(Xtr, to_t(Xtr, ytr, target), sample_weight=weights(str_, mode))
            row = dict(weighting=mode, target=target)
            ratios = []
            for k, (X, y) in va.items():
                r, p = mae(y, from_o(X, m.predict(X), target)), mae(y, X[:, F.LAG1])
                row[f"{k}_val_mae"] = round(r, 4); row[f"{k}_prev_mae"] = round(p, 4)
                ratios.append(r / p)
            row["mean_ratio"] = round(float(np.mean(ratios)), 4)
            row["fit_sec"] = round(time.time() - t1, 1)
            sel_rows.append(row)
            print(f"[通用] {mode:8s} {target:5s} 平均 MAE/上一格 = {row['mean_ratio']:.4f} "
                  f"({row['fit_sec']} 秒) " + " ".join(f"{k}={row[k + '_val_mae']}" for k in va), flush=True)
            del m
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(os.path.join(OUT, "rf_selection.csv"), index=False)

    full = {"Azure": az_xy(F.WINDOW, S)}
    for name, sub in SYN:
        full[name] = load_examples([syn_dir(sub, 22), syn_dir(sub, 33)])
    Xall, yall, sall = pool(full)
    del tr, va, Xtr, ytr
    for mode, key in [("natural", "rf_universal"), ("balanced", "rf_universal_bal")]:
        target = sel[sel.weighting == mode].sort_values("mean_ratio").iloc[0].target
        m = build_model("random_forest", RF_PARAMS, args.seed)
        m.fit(Xall, to_t(Xall, yall, target), sample_weight=weights(sall, mode))
        b = dict(model=m, model_name="random_forest", params=RF_PARAMS, target=target, window=F.WINDOW,
                 weighting=mode, n_train=int(len(yall)))
        joblib.dump(b, os.path.join(args.models, f"universal_rf_{mode}.joblib"), compress=3)
        info[key] = {w: dict(target=target, params=RF_PARAMS, weighting=mode,
                             trained_on="Azure 500 台 × 7 天 + 四種合成負載種子 22、33") for w in tests}
        for w in tests:
            bundles[key][w] = b
        print(f"[通用] {mode} 最終模型：{target}，{len(yall):,} 筆，累計 {time.time() - t0:.0f} 秒", flush=True)

    # ---------- 測試 ----------
    rows = []
    cases = pd.read_csv(os.path.join(OUT, "cases.csv"))
    for w, d in tests.items():
        pdir = os.path.join(OUT, "predictions", w)
        for key in bundles:
            b = bundles[key][w]
            meta = T.predict_case(b, d)
            assert T.leakage_check(b, d, n=5) < 1e-9
            meta[["vm_id", "target_time_slot", "predicted_cpu_mips"]].to_csv(
                os.path.join(pdir, f"{key}.csv"), index=False, lineterminator="\n")
            ml = (meta.predicted_cpu_mips - meta.actual_cpu_mips).abs().mean()
            prev = (meta.prev_cpu_mips - meta.actual_cpu_mips).abs().mean()
            rows.append(dict(workload=w, version=key, target=b["target"], ml_mae=round(ml, 3),
                             previous_slot_mae=round(prev, 3),
                             ml_improvement_percent=round((prev - ml) / prev * 100, 2), evaluated_records=len(meta)))
            cases.loc[cases.case == w, key] = os.path.relpath(os.path.join(pdir, f"{key}.csv"), repo)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "mae_rf.csv"), index=False)
    cases.to_csv(os.path.join(OUT, "cases.csv"), index=False, lineterminator="\n")
    json.dump(info, open(os.path.join(OUT, "models_rf.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(res.pivot(index="workload", columns="version", values="ml_improvement_percent").to_string())
    print(f"完成，{time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
