#!/usr/bin/env python3
"""
12 格版本：用我們的 Azure 500 台 × 7 天資料訓練，給全組的 Azure 類測資使用。

階段 1（挑模型）：依時間切分 第 1–4 天訓練 / 第 5 天驗證 / 第 6–7 天測試，
                  level 與 delta 兩種預測目標各自調參，在測試集上比較。
階段 2（交付）  ：每種目標用驗證集選出的模型與超參數，以全部 7 天重新訓練，
                  存成 models/azure_<target>.joblib，供 team_predict.py 預測 B 的測資。

排除與 B 測資重複的 Azure VM（依 Azure 原始 ID 比對）。

用法：
    python train12_azure.py --exclude-ids b_azure_ids.txt --out outputs12 \
        --tune-gbdt 20 --tune-rf 8 --tune-ridge 5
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
from train import build_model, metrics, sample_configs

SPD = C.SLOTS_PER_DAY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", default="azure_subset/cpu_readings.csv")
    ap.add_argument("--vms", default="azure_subset/vms.csv")
    ap.add_argument("--exclude-ids", default=None, help="每行一個 Azure 原始 VM ID，這些 VM 不用於訓練")
    ap.add_argument("--out", default="outputs12")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--targets", nargs="+", default=["delta", "level"])
    ap.add_argument("--tune-gbdt", type=int, default=20)
    ap.add_argument("--tune-rf", type=int, default=8)
    ap.add_argument("--tune-ridge", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "models"), exist_ok=True)
    t0 = time.time()

    data = C.load_data(args.cpu, args.vms)
    vms = data["vms"]
    keep = np.ones(len(vms), bool)
    excluded = []
    if args.exclude_ids:
        ids = {l.strip() for l in open(args.exclude_ids, encoding="utf-8") if l.strip()}
        keep = ~vms["orig_vmid"].isin(ids).to_numpy()
        excluded = vms.loc[~keep, "vm_id"].tolist()
    print(f"排除與 B 測資重複的 VM：{excluded}")
    U = data["avg_f"][keep]           # 使用率 %（缺值已往前補）
    A = data["avg"][keep]             # 原始值（評估用，缺值為 NaN）
    S = U.shape[1]
    t_val, t_test = (4 * SPD, 5 * SPD) if S >= 7 * SPD else (int(S * 0.6), int(S * 0.75))   # 後者僅供試跑

    def xy(lo, hi):
        X, vi, si = F.windows_from_matrix(U, np.arange(lo, hi))
        return X, A[vi, si]

    Xtr, ytr = xy(F.WINDOW, t_val)
    Xva, yva = xy(t_val, t_test)
    Xte, yte = xy(t_test, S)
    mtr, mva = ~np.isnan(ytr), ~np.isnan(yva)
    def cap(y):   # metrics() 需要容量才能算 MIPS；這裡只看使用率 %，MIPS 欄等於百分點
        return np.full(len(y), 100.0)
    print(f"VM {keep.sum()} 台；樣本數 訓練 {mtr.sum():,} 驗證 {len(yva):,} 測試 {len(yte):,}；特徵 {Xtr.shape[1]} 個")

    def to_target(X, y, target):
        return y - X[:, F.LAG1] if target == "delta" else y

    def from_out(X, out, target):
        return np.clip(X[:, F.LAG1] + out if target == "delta" else out, 0, 100)

    rng_master = np.random.default_rng(args.seed)
    n_try = {"ridge": args.tune_ridge, "random_forest": args.tune_rf, "gbdt": args.tune_gbdt}
    trials, test_rows, chosen = [], [], {}
    test_rows.append(dict(target="-", model="baseline_last_value",
                          **metrics(yte, Xte[:, F.LAG1], cap(yte))))
    for target in args.targets:
        rng = np.random.default_rng(args.seed)       # 兩種目標試同一批超參數組合
        best = {}
        for family in ["ridge", "gbdt", "random_forest"]:
            for i, params in enumerate(sample_configs(family, n_try[family], rng)):
                t1 = time.time()
                m = build_model(family, params, args.seed)
                m.fit(Xtr[mtr], to_target(Xtr[mtr], ytr[mtr], target))
                r = metrics(yva, from_out(Xva, m.predict(Xva), target), cap(yva))
                trials.append(dict(target=target, family=family, trial=i, params=json.dumps(params),
                                   val_mae_pct=r["mae_pct"], val_under_rate=r["under_rate"],
                                   train_sec=round(time.time() - t1, 1)))
                print(f"  [{target}] {family:13s} #{i:<2d} 驗證 MAE={r['mae_pct']:.4f} ({trials[-1]['train_sec']} 秒) {params}",
                      flush=True)
                if family not in best or r["mae_pct"] < best[family][0]:
                    best[family] = (r["mae_pct"], params)
        fam = min(best, key=lambda f: best[f][0])
        chosen[target] = dict(family=fam, params=best[fam][1], val_mae=best[fam][0])
        print(f"[{target}] 驗證集最佳：{fam} {best[fam][1]}", flush=True)

        # 階段 1 的測試：用第 1–5 天重新訓練最佳模型，在第 6–7 天評估
        Xfit = np.vstack([Xtr[mtr], Xva[mva]]); yfit = np.concatenate([ytr[mtr], yva[mva]])
        m = build_model(fam, best[fam][1], args.seed)
        m.fit(Xfit, to_target(Xfit, yfit, target))
        test_rows.append(dict(target=target, model=fam, **metrics(yte, from_out(Xte, m.predict(Xte), target), cap(yte))))

        # 階段 2：用全部 7 天重新訓練，存成交付用模型
        Xall = np.vstack([Xfit, Xte[~np.isnan(yte)]]); yall = np.concatenate([yfit, yte[~np.isnan(yte)]])
        m = build_model(fam, best[fam][1], args.seed)
        m.fit(Xall, to_target(Xall, yall, target))
        joblib.dump(dict(model=m, model_name=fam, params=best[fam][1], target=target, window=F.WINDOW,
                         feature_names=F.feature_names(), trained_on="azure_500vm_7days",
                         excluded_vm_ids=excluded, n_train=int(len(yall))),
                    os.path.join(args.out, "models", f"azure_{target}.joblib"), compress=3)

    pd.DataFrame(trials).to_csv(os.path.join(args.out, "azure_tuning_trials.csv"), index=False)
    tdf = pd.DataFrame(test_rows)
    tdf.to_csv(os.path.join(args.out, "azure_internal_test.csv"), index=False)
    json.dump(dict(chosen=chosen, excluded_vm_ids=excluded, seconds=round(time.time() - t0, 1)),
              open(os.path.join(args.out, "azure_run_info.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("\n內部測試（第 6–7 天，使用率 %）\n", tdf[["target", "model", "mae_pct", "under_rate", "p95_abs_err_pct"]].to_string(index=False))
    print(f"完成，{time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
