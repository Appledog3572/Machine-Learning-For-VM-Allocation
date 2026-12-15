#!/usr/bin/env python3
"""
12 格版本：用 B 的 stress 合成測資訓練（和同學的做法相同的切分）。

每個情境（ramp / sudden）分開訓練：
  挑模型：種子 11、22 訓練，種子 33 驗證，level / delta × 三種模型各自調參
  交付  ：用驗證集選出的設定，以種子 11、22、33 全部重新訓練
測試用的種子 44、55、66 完全不參與訓練（另外用 B 的 generate.py 產生）。

用法：
    python train12_stress.py --data <repo>/B_VM測資/data/stress --out outputs12
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd

import cml12 as F
from train import build_model, metrics, sample_configs


def load_examples(folders):
    Xs, ys = [], []
    for d in folders:
        vms, series = F.load_team_case(d)
        meta, W, y = F.team_windows(vms, series, targets_mode="all")
        Xs.append(F.features_from_windows(W)); ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="B 的 stress 資料夾（底下有 ramp/、sudden/）")
    ap.add_argument("--out", default="outputs12")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tune-gbdt", type=int, default=12)
    ap.add_argument("--tune-rf", type=int, default=8)
    ap.add_argument("--tune-ridge", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "models"), exist_ok=True)
    n_try = {"ridge": args.tune_ridge, "random_forest": args.tune_rf, "gbdt": args.tune_gbdt}
    trials, chosen = [], {}
    for scen in ["ramp", "sudden"]:
        d = lambda s: os.path.join(args.data, scen, f"seed_{s}")
        Xtr, ytr = load_examples([d(11), d(22)])
        Xva, yva = load_examples([d(33)])
        Xall, yall = load_examples([d(11), d(22), d(33)])
        cap = lambda y: np.full(len(y), 100.0)
        print(f"[{scen}] 訓練 {len(ytr)} 筆、驗證 {len(yva)} 筆；基準線驗證 MAE "
              f"{metrics(yva, Xva[:, F.LAG1], cap(yva))['mae_pct']:.3f}")
        for target in ["delta", "level"]:
            rng = np.random.default_rng(args.seed)
            best = None
            for family in ["ridge", "gbdt", "random_forest"]:
                for i, params in enumerate(sample_configs(family, n_try[family], rng)):
                    m = build_model(family, params, args.seed)
                    m.fit(Xtr, ytr - Xtr[:, F.LAG1] if target == "delta" else ytr)
                    out = m.predict(Xva)
                    p = np.clip(Xva[:, F.LAG1] + out if target == "delta" else out, 0, 100)
                    r = metrics(yva, p, cap(yva))
                    trials.append(dict(scenario=scen, target=target, family=family, trial=i,
                                       params=json.dumps(params), val_mae_pct=r["mae_pct"]))
                    if best is None or r["mae_pct"] < best[0]:
                        best = (r["mae_pct"], family, params)
            mae, fam, params = best
            chosen[f"{scen}_{target}"] = dict(family=fam, params=params, val_mae=mae)
            print(f"  [{scen}/{target}] 驗證最佳 {fam} MAE={mae:.3f} {params}")
            m = build_model(fam, params, args.seed)
            m.fit(Xall, yall - Xall[:, F.LAG1] if target == "delta" else yall)
            joblib.dump(dict(model=m, model_name=fam, params=params, target=target, window=F.WINDOW,
                             feature_names=F.feature_names(), trained_on=f"stress_{scen}_seeds_11_22_33",
                             n_train=int(len(yall))),
                        os.path.join(args.out, "models", f"stress_{scen}_{target}.joblib"), compress=3)
    pd.DataFrame(trials).to_csv(os.path.join(args.out, "stress_tuning_trials.csv"), index=False)
    json.dump(chosen, open(os.path.join(args.out, "stress_run_info.json"), "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
