#!/usr/bin/env python3
"""
通用模型的「一小時最高值」版本：輸入一樣只看前 12 格（t−12 … t−1），
預測目標改成接下來 12 格（t … t+11，VM 存在的時段內）的最高 CPU 使用率。

動機（TECHNICAL.md 第 16 節）：D 的放置規則只在 VM 到達時估一次負載、之後不遷移，
超載多半發生在放置之後；預測「下一格」再準也看不到之後的上升。

與 univ.py 相同：資料（Azure 抽樣 + B 產生器種子 100–169）、切分、特徵（rel+level）、目標用變化量。
挑選：RF 與 GBDT 各數組超參數，評分 = 六種來源「模型 MAE ÷ 以最後一格當最高值的 MAE」的平均。

用法：python univ_peak.py --gen <gen_univ> [--horizon 12]
輸出：models/universal_peak1h.joblib、peak_selection.csv、peak_validation.csv
"""
import argparse
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import cml_common as C
import univ as U
from train import build_model, sample_configs

warnings.filterwarnings("ignore", "All-NaN slice")


def future_max(Y, ts, H):
    """每個 t 的 max(Y[:, t : t+H])，忽略 NaN（VM 已不存在）；Y[:, t] 本身是 NaN 時回傳 NaN。"""
    pad = np.concatenate([Y, np.full((Y.shape[0], H - 1), np.nan)], axis=1)
    m = np.nanmax(sliding_window_view(pad, H, axis=1)[:, ts, :], axis=2)
    m[np.isnan(Y[:, ts])] = np.nan
    return m


def peak_xy(Umat, Y, ts, H):
    ts = np.asarray(ts)
    W = sliding_window_view(Umat, U.WIN, axis=1)[:, ts - U.WIN, :].reshape(-1, U.WIN)
    y = future_max(Y, ts, H).reshape(-1)
    ok = ~np.isnan(W).any(1) & ~np.isnan(y)
    return W[ok], y[ok]


def team_peak_xy(folders, H):
    Ws, ys = [], []
    for d in folders:
        _, M = U.case_matrix(d)
        W, y = peak_xy(M, M, np.arange(U.WIN, M.shape[1]), H)
        Ws.append(W); ys.append(y)
    return np.vstack(Ws), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--cpu", default="azure_subset/cpu_readings.csv")
    ap.add_argument("--vms", default="azure_subset/vms.csv")
    ap.add_argument("--exclude-ids", default="b_azure_ids.txt")
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--features", default="rel+level")
    ap.add_argument("--out-model", default="models/universal_peak1h.joblib")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    t0 = time.time(); H = args.horizon; fs = args.features
    rng = np.random.default_rng(args.seed)
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    gen = lambda name, seeds: [os.path.join(args.gen, U.SYN[name], f"seed_{s}") for s in seeds]
    SPD = C.SLOTS_PER_DAY

    data = C.load_data(args.cpu, args.vms)
    ids = {l.strip() for l in open(args.exclude_ids, encoding="utf-8") if l.strip()}
    keep = ~data["vms"]["orig_vmid"].isin(ids).to_numpy()
    Ua, Ya = data["avg_f"][keep], data["avg"][keep]

    train = {"Azure": U.sample(*peak_xy(Ua, Ya, np.arange(U.WIN, 4 * SPD - H), H), 50000, rng)}
    val = {"Azure": peak_xy(Ua, Ya, np.arange(4 * SPD, 5 * SPD), H)}
    for name in U.SYN:
        train[name] = team_peak_xy(gen(name, range(100, 160)), H)
        val[name] = team_peak_xy(gen(name, range(160, 170)), H)
    log("訓練筆數：" + "、".join(f"{k} {len(v[1]):,}" for k, v in train.items()))
    Wtr = np.vstack([v[0] for v in train.values()]); ytr = np.concatenate([v[1] for v in train.values()])
    Xtr = U.FEATS[fs](Wtr)

    def score(m):
        r = {}
        for k, (W, y) in val.items():
            p = np.clip(W[:, -1] + m.predict(U.FEATS[fs](W)), 0, 100)
            r[k] = dict(ratio=np.mean(np.abs(p - y)) / np.mean(np.abs(W[:, -1] - y)),
                        mae=np.mean(np.abs(p - y)), base_mae=np.mean(np.abs(W[:, -1] - y)),
                        under=np.mean(p < y), base_under=np.mean(W[:, -1] < y))
        return r

    trials = []
    for family, n in (("random_forest", 4), ("gbdt", 4)):
        for i, params in enumerate(sample_configs(family, n, np.random.default_rng(args.seed))):
            m = build_model(family, params, args.seed).fit(Xtr, ytr - Wtr[:, -1])
            r = score(m)
            trials.append(dict(family=family, trial=i, params=json.dumps(params),
                               mean_ratio=round(float(np.mean([v["ratio"] for v in r.values()])), 4),
                               **{f"{k}_ratio": round(v["ratio"], 4) for k, v in r.items()}))
            log(f"{family:13s} #{i} 平均 MAE/最後一格 {trials[-1]['mean_ratio']:.4f}  "
                + " ".join(f"{k[:6]}={v['ratio']:.3f}" for k, v in r.items()))
    tri = pd.DataFrame(trials)
    tri.to_csv("peak_selection.csv", index=False)
    best = tri.sort_values("mean_ratio").iloc[0]
    family, params = best.family, json.loads(best.params)
    m = build_model(family, params, args.seed).fit(Xtr, ytr - Wtr[:, -1])
    r = score(m)
    pd.DataFrame([dict(source=k, **{kk: round(vv, 4) for kk, vv in v.items()}) for k, v in r.items()]).to_csv(
        "peak_validation.csv", index=False)
    log(f"最佳 {family} {params}；驗證（使用率 %）：\n" + pd.read_csv("peak_validation.csv").to_string(index=False))

    final = {"Azure": U.sample(*peak_xy(Ua, Ya, np.arange(U.WIN, Ua.shape[1] - H), H), 70000, rng)}
    for name in U.SYN:
        final[name] = team_peak_xy(gen(name, range(100, 170)), H)
    Wf = np.vstack([v[0] for v in final.values()]); yf = np.concatenate([v[1] for v in final.values()])
    model = build_model(family, params, args.seed).fit(U.FEATS[fs](Wf), yf - Wf[:, -1])
    os.makedirs(os.path.dirname(args.out_model), exist_ok=True)
    joblib.dump(dict(model=model, model_name=family, params=params, features=fs, target="delta",
                     window=U.WIN, horizon=H, predicts="max over the next horizon slots", n_train=int(len(yf))),
                args.out_model, compress=3)
    log(f"最終模型 {len(yf):,} 筆 → {args.out_model}")


if __name__ == "__main__":
    main()
