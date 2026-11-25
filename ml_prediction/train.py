#!/usr/bin/env python3
"""
C 部分：訓練「用前幾個時段預測下一時段 CPU」的迴歸模型，並和基準線比較。

流程：
  1. 依時間切成 訓練 / 驗證 / 測試（不打亂，避免偷看未來）
  2. 只用訓練+驗證期間的資料，把 VM 分成 stable / periodic / bursty（Alelyani 式 k-means）
  3. 在訓練集訓練 Ridge、隨機森林、梯度提升樹；用驗證集 MAE 挑出最佳模型
  4. 用訓練+驗證重新訓練最佳模型，在測試集上和基準線比較
  5. 輸出：model.joblib、MAE 表、各類型 MAE、預測 CSV（給 D）、圖

用法：
    python train.py --cpu azure_subset/cpu_readings.csv --vms azure_subset/vms.csv --out outputs
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import cml_common as C


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def hyperparams(m):
    """取出模型的超參數（只留可寫成 JSON 的值）。"""
    est = m.steps[-1][1] if hasattr(m, "steps") else m
    return {k: v for k, v in est.get_params(deep=False).items()
            if isinstance(v, (int, float, str, bool, type(None)))}


# 預設超參數（不調參時使用）
DEFAULTS = {
    "ridge": dict(alpha=1.0),
    "random_forest": dict(n_estimators=80, min_samples_leaf=20, max_features=0.5, max_samples=0.3),
    "gbdt": dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=50,
                 l2_regularization=1.0),
}

# 調參的搜尋空間（隨機搜尋）
SEARCH = {
    "ridge": dict(alpha=[0.01, 0.1, 1.0, 10.0, 100.0]),
    "random_forest": dict(n_estimators=[80], min_samples_leaf=[5, 10, 20, 50],
                          max_features=[0.3, 0.5, 0.8], max_samples=[0.2, 0.3, 0.5]),
    "gbdt": dict(max_iter=[200, 400, 600], learning_rate=[0.03, 0.05, 0.08, 0.12],
                 max_leaf_nodes=[15, 31, 63, 127], min_samples_leaf=[20, 50, 100, 200],
                 l2_regularization=[0.0, 0.1, 1.0, 10.0]),
}


def build_model(family, params, seed):
    if family == "ridge":
        return make_pipeline(StandardScaler(), Ridge(**params))
    if family == "random_forest":
        return RandomForestRegressor(n_jobs=-1, random_state=seed, **params)
    if family == "gbdt":
        return HistGradientBoostingRegressor(early_stopping=False, random_state=seed, **params)
    raise ValueError(family)


def sample_configs(family, n, rng):
    """第一組永遠是預設值；其餘從搜尋空間隨機抽（不重複）。ridge 的空間小，直接全試。"""
    space = SEARCH[family]
    keys = list(space)
    all_combos = [dict(zip(keys, vals)) for vals in __import__("itertools").product(*space.values())]
    if n <= 1:
        return [DEFAULTS[family]]
    if family == "ridge" or n >= len(all_combos):
        return all_combos
    configs = [DEFAULTS[family]]
    order = rng.permutation(len(all_combos))
    for i in order:
        c = all_combos[i]
        if c not in configs:
            configs.append(c)
        if len(configs) >= n:
            break
    return configs


def metrics(y, p, cap):
    ok = ~np.isnan(y)
    y, p, cap = y[ok], p[ok], cap[ok]
    err = p - y
    return dict(
        n=int(ok.sum()),
        mae_pct=float(np.abs(err).mean()),                     # 平均絕對誤差（使用率百分點）
        mae_mips=float((np.abs(err) / 100 * cap).mean()),      # 換成 MIPS
        p95_abs_err_pct=float(np.percentile(np.abs(err), 95)),
        under_rate=float((err < 0).mean()),                    # 低估比例
        mean_under_pct=float((-err[err < 0]).mean()) if (err < 0).any() else 0.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", default="azure_subset/cpu_readings.csv")
    ap.add_argument("--vms", default="azure_subset/vms.csv")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="main", help="這次實驗的名稱，會寫進 experiment_log.csv")
    ap.add_argument("--no-daily", action="store_true", help="不使用「昨天同一時間」特徵（比較實驗用）")
    ap.add_argument("--mips-per-core", type=float, default=C.MIPS_PER_CORE)
    ap.add_argument("--log", default="experiment_log.csv", help="所有實驗共用的紀錄檔")
    ap.add_argument("--target", choices=["level", "delta"], default="level",
                    help="level = 直接預測下一格的值；delta = 預測「下一格 − 上一格」的變化量，再加回上一格")
    ap.add_argument("--tune-gbdt", type=int, default=1, help="梯度提升樹要試幾組超參數（1 = 只用預設）")
    ap.add_argument("--tune-rf", type=int, default=1, help="隨機森林要試幾組超參數")
    ap.add_argument("--tune-ridge", type=int, default=1, help="Ridge：>1 時試完全部 5 個 alpha")
    args = ap.parse_args()
    C.MIPS_PER_CORE = args.mips_per_core
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    data = C.load_data(args.cpu, args.vms)
    S = data["n_slots"]
    daily = C.use_daily(S) and not args.no_daily
    t_val, t_test = C.split_slots(S)
    s0 = C.min_target_slot(daily)
    print(f"VM {len(data['vm_ids'])} 台，{S} 格（{S / C.SLOTS_PER_DAY:.2f} 天），日週期特徵={'開' if daily else '關'}")
    print(f"切分：訓練 [{s0}, {t_val})  驗證 [{t_val}, {t_test})  測試 [{t_test}, {S})")

    # ---- VM 分型：只看測試期之前
    # 分型一律用「一天前」的自相關判斷週期性（只要資料夠長），不受 --no-daily 影響，
    # 這樣比較「有沒有日週期特徵」時，VM 分型保持不變
    types = C.classify_vms(data["avg_f"], t_test, C.use_daily(S), seed=args.seed)
    types.insert(0, "vm_id", data["vm_ids"])
    types.to_csv(os.path.join(args.out, "vm_types.csv"), index=False)
    print("VM 類型：", types["vm_type"].value_counts().to_dict())

    cap_all = C.capacity_mips(data["vms"])

    def xy(lo, hi):
        X, vi, si = C.build_features(data, types, np.arange(lo, hi), daily)
        y = C.targets(data, vi, si)
        return X, y, vi, si

    Xtr, ytr, _, _ = xy(s0, t_val)
    Xva, yva, viva, siva = xy(t_val, t_test)
    Xte, yte, vite, site = xy(t_test, S)
    mtr = ~np.isnan(ytr)
    print(f"樣本數：訓練 {mtr.sum():,}  驗證 {len(yva):,}  測試 {len(yte):,}")

    # ---- 基準線
    lag1 = C.feature_names(daily).index("lag_1")
    base_va, base_te = Xva[:, lag1], Xte[:, lag1]
    delta = args.target == "delta"

    def to_target(X, y):
        """訓練用的答案：delta 模式下改成「下一格 − 上一格」。"""
        return y - X[:, lag1] if delta else y

    def from_output(X, out):
        """模型輸出換回最終預測值：delta 模式下加回上一格。"""
        return np.clip(X[:, lag1] + out if delta else out, 0, 100)

    print(f"預測目標：{'變化量（delta）' if delta else '數值（level）'}")

    # ---- 調參 + 挑模型：所有比較都只看驗證集，測試集完全不碰
    rng = np.random.default_rng(args.seed)
    n_try = {"ridge": args.tune_ridge, "random_forest": args.tune_rf, "gbdt": args.tune_gbdt}
    trials = []
    best_params = {}
    for family in ["ridge", "gbdt", "random_forest"]:
        configs = sample_configs(family, n_try[family], rng)
        for i, params in enumerate(configs):
            t1 = time.time()
            m = build_model(family, params, args.seed)
            m.fit(Xtr[mtr], to_target(Xtr[mtr], ytr[mtr]))
            p = from_output(Xva, m.predict(Xva))
            r = metrics(yva, p, cap_all[viva])
            trials.append(dict(family=family, trial=i, params=json.dumps(params), val_mae_pct=r["mae_pct"],
                               val_under_rate=r["under_rate"], train_sec=round(time.time() - t1, 1)))
            print(f"  [驗證] {family:13s} #{i:<2d} MAE={r['mae_pct']:.4f}  ({trials[-1]['train_sec']} 秒)  {params}",
                  flush=True)
        fam = [t for t in trials if t["family"] == family]
        best_params[family] = json.loads(min(fam, key=lambda t: t["val_mae_pct"])["params"])
    trials_df = pd.DataFrame(trials)
    trials_df.to_csv(os.path.join(args.out, "tuning_trials.csv"), index=False)

    val_rows = [dict(model="baseline_last_value", **metrics(yva, base_va, cap_all[viva]))]
    for family in ["ridge", "random_forest", "gbdt"]:
        b = trials_df[trials_df.family == family].sort_values("val_mae_pct").iloc[0]
        val_rows.append(dict(model=family, mae_pct=b.val_mae_pct, under_rate=b.val_under_rate,
                             n_trials=int((trials_df.family == family).sum()), best_params=b.params))
    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(os.path.join(args.out, "validation_mae.csv"), index=False)
    best = val_df[val_df.model != "baseline_last_value"].sort_values("mae_pct").iloc[0]["model"]
    print(f"驗證集最佳模型：{best}  {best_params[best]}")

    # ---- 用 訓練+驗證 重新訓練所有模型，在測試集上評估
    Xfit = np.vstack([Xtr[mtr], Xva[~np.isnan(yva)]])
    yfit = np.concatenate([ytr[mtr], yva[~np.isnan(yva)]])
    preds = {"baseline_last_value": base_te}
    if daily:
        preds["baseline_same_time_yesterday"] = Xte[:, C.feature_names(daily).index("day_lag")]
    fitted = {}
    for name in ["ridge", "random_forest", "gbdt"]:
        m = build_model(name, best_params[name], args.seed)
        m.fit(Xfit, to_target(Xfit, yfit))
        fitted[name] = m
        preds[name] = from_output(Xte, m.predict(Xte))

    vt = types["vm_type"].to_numpy()[vite]
    rows, rows_t = [], []
    for name, p in preds.items():
        rows.append(dict(model=name, **metrics(yte, p, cap_all[vite])))
        for t in C.TYPE_NAMES:
            k = vt == t
            rows_t.append(dict(model=name, vm_type=t, n_vms=int((types.vm_type == t).sum()),
                               **metrics(yte[k], p[k], cap_all[vite][k])))
    test_df = pd.DataFrame(rows)
    type_df = pd.DataFrame(rows_t)
    test_df.to_csv(os.path.join(args.out, "mae_table.csv"), index=False)
    type_df.to_csv(os.path.join(args.out, "mae_by_type.csv"), index=False)

    # 給報告看的寬表：列 = 方法，欄 = 類型 MAE
    wide = type_df.pivot(index="model", columns="vm_type", values="mae_pct")[list(C.TYPE_NAMES)]
    wide["all"] = test_df.set_index("model")["mae_pct"]
    wide = wide.loc[list(preds.keys())].round(3)
    wide.to_csv(os.path.join(args.out, "mae_summary.csv"))
    print("\n測試集 MAE（使用率百分點）\n", wide.to_string())

    # ---- 存模型
    bundle = dict(model=fitted[best], model_name=best, target=args.target, daily=daily, feature_names=C.feature_names(daily),
                  vm_types=types[["vm_id", "vm_type"]], mips_per_core=C.MIPS_PER_CORE,
                  split=dict(train_start=int(s0), val_start=int(t_val), test_start=int(t_test), n_slots=int(S)))
    joblib.dump(bundle, os.path.join(args.out, "model.joblib"), compress=3)

    # ---- 測試期預測明細（給 predict / 畫圖 / E 分析用）
    detail = pd.DataFrame(dict(vm_id=data["vm_ids"][vite], target_time_slot=site, vm_type=vt,
                               actual_cpu_pct=yte, **{f"pred_{k}": v for k, v in preds.items()}))
    detail.to_csv(os.path.join(args.out, "test_predictions_detail.csv"), index=False, float_format="%.4f")

    import sklearn
    info = dict(
        tag=args.tag, finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
        best_model=best, target=args.target, daily_features=daily, seed=args.seed,
        n_vms=len(data["vm_ids"]), n_slots=int(S), split=bundle["split"],
        config=dict(slots_per_day=C.SLOTS_PER_DAY, k_lags=C.K_LAGS, roll_windows=list(C.ROLL_WINDOWS),
                    mips_per_core=C.MIPS_PER_CORE, n_features=len(C.feature_names(daily))),
        hyperparams={n: hyperparams(m) for n, m in fitted.items()},
        tuning=dict(n_trials={k: int(v) for k, v in trials_df.family.value_counts().items()},
                    best_params=best_params),
        data=dict(cpu=args.cpu, cpu_sha256=sha256(args.cpu), vms=args.vms, vms_sha256=sha256(args.vms)),
        versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                      numpy=np.__version__, pandas=pd.__version__),
        seconds=round(time.time() - t0, 1))
    json.dump(info, open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    # ---- 追加到共用實驗紀錄（每次執行一列）
    row = dict(finished_at=info["finished_at"], tag=args.tag, out_dir=args.out, data_sha=info["data"]["cpu_sha256"],
               target=args.target, n_vms=info["n_vms"], days=round(S / C.SLOTS_PER_DAY, 2), daily_features=daily, seed=args.seed,
               n_trials=len(trials_df), best_params=json.dumps(best_params[best]),
               best_model=best, val_mae_best=round(float(val_df.set_index("model").loc[best, "mae_pct"]), 4))
    for m in ["baseline_last_value", best]:
        short = "baseline" if m == "baseline_last_value" else "model"
        for col in list(C.TYPE_NAMES) + ["all"]:
            row[f"test_mae_{short}_{col}"] = wide.loc[m, col]
        row[f"test_under_rate_{short}"] = round(float(test_df.set_index("model").loc[m, "under_rate"]), 4)
    log_exists = os.path.exists(args.log)
    pd.DataFrame([row]).to_csv(args.log, mode="a", header=not log_exists, index=False, encoding="utf-8")
    print(f"\n完成，共 {time.time() - t0:.0f} 秒。輸出在 {args.out}/")


if __name__ == "__main__":
    main()
