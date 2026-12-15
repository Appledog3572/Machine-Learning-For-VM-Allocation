#!/usr/bin/env python3
"""
通用模型（一個模型負責所有負載，預測時不知道新 VM 是哪一類）。

改善點：
 1. 資料：用 B 的 generate.py 多產生種子 100–169（Periodic / Steady / Bursty / Stress-Ramp / Stress-Sudden），
          100–159 訓練、160–169 驗證；Azure 抽樣，讓各來源筆數相近，不調權重。
          測試用的種子 11、22、33、44、55、66 與 B 的 azure_v2_* 完全不參與訓練。
 2. 特徵：abs（原本 28 個，多數是絕對水位）/ rel（27 個，全部相對最後一格）/ rel+level（rel 再加目前水位）
          目標一律是變化量（delta）；Ridge / GBDT / RF 調參，用驗證集挑
          評分 = 六種來源各自「模型 MAE / 上一格 MAE」的平均
 3. 線上自動選擇：每台 VM 同時算 ML、上一格、線性趨勢三種預測，
          依「這台 VM 最近 k 格」各方法的實際誤差，選最準的（hard）或依誤差反比加權（weighted）。
          只用到 t 之前已經發生的資料。
 4. 留一類測試：輪流把一種負載完全拿掉再訓練，測模型遇到沒看過的型態時的表現。

用法：python univ.py --repo <repo> --gen <新種子資料夾> --stress-test <含種子 44/55/66 的資料夾>
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import cml_common as C
import cml12 as F
from train import build_model, sample_configs

WIN = F.WINDOW
SPD = C.SLOTS_PER_DAY
SYN = {"Periodic": "periodic", "Steady": "steady", "Bursty": "bursty",
       "Stress-Ramp": "stress/ramp", "Stress-Sudden": "stress/sudden"}
SOURCES = ["Azure"] + list(SYN)
CHART = ["Azure", "Periodic", "Steady", "Stress-Ramp", "Stress-Sudden"]
METHODS = ["ml", "prev", "trend"]


# ------------------------------------------------------------------ 特徵
def rel_features(W, with_level=False):
    W = np.asarray(W, float)
    last = W[:, -1]
    f = [W[:, :-1] - last[:, None]]                                       # 11：前面各格 − 最後一格
    f.append(np.column_stack([last - W[:, -2], F._slope(W[:, -3:]), F._slope(W)]))
    for w in F.STAT_WINDOWS:
        h = W[:, -w:]
        f.append(np.column_stack([h.mean(1) - last, h.std(1), h.min(1) - last, h.max(1) - last]))
    f.append((last - W[:, :9].mean(1))[:, None])
    if with_level:
        f.append(last[:, None])
    return np.hstack(f)


FEATS = {"abs": F.features_from_windows,
         "rel": lambda W: rel_features(W, False),
         "rel+level": lambda W: rel_features(W, True)}


def make_predict_fn(model, fs):
    def fn(W):
        return np.clip(W[:, -1] + model.predict(FEATS[fs](W)), 0, 100)
    return fn


# ------------------------------------------------------------------ 資料
def case_matrix(folder):
    """B 格式測資 → (vms, U)：U[i, slot] = 使用率 %，VM 不存在的時段為 NaN。"""
    vms, series = F.load_team_case(folder)
    S = max(max(s) for s in series.values()) + 1
    U = np.full((len(vms), S), np.nan)
    for i, v in enumerate(vms.itertuples()):
        for k, val in series[v.vm_id].items():
            U[i, k] = val / v.capacity * 100
    return vms.reset_index(drop=True), U


def windows_xy(U, Y, ts):
    """回傳 ts 範圍內、前 12 格完整且有實際值的 (W, y)。"""
    ts = np.asarray(ts)
    W = sliding_window_view(U, WIN, axis=1)[:, ts - WIN, :].reshape(-1, WIN)
    y = Y[:, ts].reshape(-1)
    ok = ~np.isnan(W).any(1) & ~np.isnan(y)
    return W[ok], y[ok]


def team_xy(folders):
    Ws, ys = [], []
    for d in folders:
        _, U = case_matrix(d)
        W, y = windows_xy(U, U, np.arange(WIN, U.shape[1]))
        Ws.append(W); ys.append(y)
    return np.vstack(Ws), np.concatenate(ys)


def sample(W, y, n, rng):
    if len(y) <= n:
        return W, y
    i = rng.choice(len(y), n, replace=False)
    return W[i], y[i]


# ------------------------------------------------------------------ 三種預測 + 線上選擇
def preds_matrix(predict_fn, U, t_lo, t_hi):
    n, S = U.shape
    P = {m: np.full((n, S), np.nan) for m in METHODS}
    ts = np.arange(max(t_lo, WIN), min(t_hi, S))
    W = sliding_window_view(U, WIN, axis=1)[:, ts - WIN, :].reshape(-1, WIN)
    ok = ~np.isnan(W).any(1)
    ml = np.full(len(W), np.nan)
    if ok.any():
        ml[ok] = predict_fn(W[ok])
    trend = np.clip(W.mean(1) + F._slope(W) * (WIN / 2 + 0.5), 0, 100)   # 12 格回歸線外推到下一格
    for m, v in (("ml", ml), ("prev", W[:, -1]), ("trend", trend)):
        P[m][:, ts] = v.reshape(n, len(ts))
    return P


def select(P, Y, ts, k, mode, eps=1.0):
    """在 ts 的每一格，依該 VM 前 k 格（不含當格）各方法的平均絕對誤差，選最準或加權。"""
    E = np.stack([np.abs(P[m] - Y) for m in METHODS])          # (3, n, S)
    out = np.full(P["ml"].shape, np.nan)
    used_ml = np.full(P["ml"].shape, np.nan)
    cand_all = np.stack([P[m] for m in METHODS])               # (3, n, S)
    for t in ts:
        e = E[:, :, max(0, t - k):t]
        cnt = (~np.isnan(e)).sum(2)
        err = np.where(cnt > 0, np.nansum(e, 2) / np.maximum(cnt, 1), np.nan)   # (3, n)
        cand = cand_all[:, :, t]
        no_hist = np.isnan(err).any(0)
        if mode == "hard":
            idx = np.where(no_hist, 0, np.argmin(np.nan_to_num(err, nan=np.inf), 0))
            out[:, t] = cand[idx, np.arange(cand.shape[1])]
            used_ml[:, t] = (idx == 0)
        else:
            w = 1.0 / (np.nan_to_num(err, nan=1.0) + eps)
            out[:, t] = np.where(no_hist, cand[0], (w * cand).sum(0) / w.sum(0))
            used_ml[:, t] = np.where(no_hist, 1.0, w[0] / w.sum(0))
    return out, used_ml


def mae_ratio(pred, prev, Y, mask):
    a, p, q = Y[mask], pred[mask], prev[mask]
    ok = ~np.isnan(a) & ~np.isnan(p)
    return float(np.mean(np.abs(p[ok] - a[ok])) / np.mean(np.abs(q[ok] - a[ok])))


# ------------------------------------------------------------------ 主程式
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--gen", required=True, help="generate.py 產生的種子 100–169")
    ap.add_argument("--stress-test", required=True, help="含 stress/{ramp,sudden}/seed_{44,55,66}")
    ap.add_argument("--cpu", default="azure_subset/cpu_readings.csv")
    ap.add_argument("--vms", default="azure_subset/vms.csv")
    ap.add_argument("--exclude-ids", default="b_azure_ids.txt")
    ap.add_argument("--models", default="outputs12/models")
    ap.add_argument("--azure-train", type=int, default=50000)
    ap.add_argument("--azure-final", type=int, default=70000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    repo = os.path.abspath(args.repo)
    B = os.path.join(repo, "B_VM測資", "data")
    OUT = os.path.join(repo, "ml_prediction", "c_charts")
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    gen = lambda name, seeds: [os.path.join(args.gen, SYN[name], f"seed_{s}") for s in seeds]
    TRAIN_SEEDS, VAL_SEEDS = range(100, 160), range(160, 170)

    # ---------- Azure
    data = C.load_data(args.cpu, args.vms)
    ids = {l.strip() for l in open(args.exclude_ids, encoding="utf-8") if l.strip()}
    keep = ~data["vms"]["orig_vmid"].isin(ids).to_numpy()
    U_az, Y_az = data["avg_f"][keep], data["avg"][keep]
    S_az = U_az.shape[1]

    # ---------- 訓練 / 驗證資料
    train = {"Azure": sample(*windows_xy(U_az, Y_az, np.arange(WIN, 4 * SPD)), args.azure_train, rng)}
    for name in SYN:
        train[name] = team_xy(gen(name, TRAIN_SEEDS))
    log("訓練筆數：" + "、".join(f"{k} {len(v[1]):,}" for k, v in train.items()))
    # 驗證：保留矩陣形式，ML 與線上選擇都在同一批格子上評分
    val = {"Azure": [(U_az, Y_az, np.arange(4 * SPD, 5 * SPD))]}
    for name in SYN:
        val[name] = []
        for d in gen(name, VAL_SEEDS):
            _, U = case_matrix(d)
            val[name].append((U, U, np.arange(WIN, U.shape[1])))

    def pooled(parts, drop=()):
        ks = [k for k in parts if k not in drop]
        return np.vstack([parts[k][0] for k in ks]), np.concatenate([parts[k][1] for k in ks])

    def val_scores(predict_fn, sel=None):
        """回傳 {來源: MAE/上一格}；sel=(k, mode) 時評線上選擇。"""
        r = {}
        for name, cases in val.items():
            num = den = 0.0
            for U, Y, ts in cases:
                lo = ts[0] - (sel[0] if sel else 0)
                P = preds_matrix(predict_fn, U, lo, ts[-1] + 1)
                pred = select(P, Y, ts, *sel)[0] if sel else P["ml"]
                mask = np.zeros(U.shape, bool); mask[:, ts] = True
                ok = mask & ~np.isnan(Y) & ~np.isnan(pred)
                num += np.abs(pred[ok] - Y[ok]).sum(); den += np.abs(P["prev"][ok] - Y[ok]).sum()
            r[name] = num / den
        return r

    # ---------- 1. 挑特徵 + 模型
    Wtr, ytr = pooled(train)
    trials = []
    for fs in FEATS:
        Xtr = FEATS[fs](Wtr)
        for family, n in (("ridge", 5), ("gbdt", 8), ("random_forest", 5)):
            for i, params in enumerate(sample_configs(family, n, np.random.default_rng(args.seed))):
                t1 = time.time()
                m = build_model(family, params, args.seed).fit(Xtr, ytr - Wtr[:, -1])
                r = val_scores(make_predict_fn(m, fs))
                trials.append(dict(features=fs, family=family, trial=i, params=json.dumps(params),
                                   mean_ratio=round(float(np.mean(list(r.values()))), 4),
                                   **{f"{k}_ratio": round(v, 4) for k, v in r.items()},
                                   sec=round(time.time() - t1, 1)))
                log(f"{fs:9s} {family:13s} #{i} 平均 MAE/上一格 {trials[-1]['mean_ratio']:.4f}  "
                    + " ".join(f"{k[:6]}={v:.3f}" for k, v in r.items()))
    tri = pd.DataFrame(trials)
    tri.to_csv(os.path.join(OUT, "univ_selection.csv"), index=False)
    best = tri.sort_values("mean_ratio").iloc[0]
    fs, family, params = best.features, best.family, json.loads(best.params)
    log(f"最佳：{fs} / {family} {params}（平均 {best.mean_ratio}）")
    m_sel = build_model(family, params, args.seed).fit(FEATS[fs](Wtr), ytr - Wtr[:, -1])
    fn_sel = make_predict_fn(m_sel, fs)

    # ---------- 3. 線上選擇的設定
    sel_rows = [dict(setting="ML only", **val_scores(fn_sel))]
    for k in (3, 6):
        for mode in ("hard", "weighted"):
            sel_rows.append(dict(setting=f"{mode}, k={k}", k=k, mode=mode, **val_scores(fn_sel, (k, mode))))
    sdf = pd.DataFrame(sel_rows)
    sdf["mean_ratio"] = sdf[SOURCES].mean(1)
    sdf.to_csv(os.path.join(OUT, "univ_selector.csv"), index=False)
    log("線上選擇（驗證，MAE/上一格）：\n" + sdf[["setting"] + SOURCES + ["mean_ratio"]].round(4).to_string(index=False))
    sb = sdf.iloc[1:].sort_values("mean_ratio").iloc[0]
    SEL = (int(sb.k), sb["mode"])

    # ---------- 最終模型：訓練 + 驗證資料一起重訓
    final = {"Azure": sample(*windows_xy(U_az, Y_az, np.arange(WIN, S_az)), args.azure_final, rng)}
    for name in SYN:
        final[name] = team_xy(gen(name, list(TRAIN_SEEDS) + list(VAL_SEEDS)))
    Wf, yf = pooled(final)
    model = build_model(family, params, args.seed).fit(FEATS[fs](Wf), yf - Wf[:, -1])
    fn = make_predict_fn(model, fs)
    joblib.dump(dict(model=model, model_name=family, params=params, features=fs, target="delta", window=WIN,
                     selector=dict(k=SEL[0], mode=SEL[1]), n_train=int(len(yf))),
                os.path.join(args.models, "universal_v2.joblib"), compress=3)
    log(f"最終模型 {len(yf):,} 筆；線上選擇 {SEL}")

    # ---------- 測試
    def test_case(predict_fn, folder):
        vms, U = case_matrix(folder)
        P = preds_matrix(predict_fn, U, 0, U.shape[1])
        life = np.zeros(U.shape, bool)
        for i, v in enumerate(vms.itertuples()):
            life[i, int(v.start_slot):int(v.end_slot)] = True
        ts = np.where(life.any(0))[0]
        S_, used = select(P, U, ts, *SEL)
        ok = life & ~np.isnan(U)
        cap = vms.capacity.to_numpy()[:, None] * np.ones(U.shape) / 100
        res = {m: np.abs(P[m] - U)[ok] * cap[ok] for m in METHODS}
        res["select"] = np.abs(S_ - U)[ok] * cap[ok]
        return dict(vms=vms, U=U, P=P, S=S_, life=ok, cap=cap, err=res, used_ml=float(np.mean(used[ok])))

    def leak_check(predict_fn, folder, n=5):
        vms, U = case_matrix(folder)
        base = test_case(predict_fn, folder)
        r = np.random.default_rng(1)
        worst = 0.0
        rows, cols = np.where(base["life"])
        for j in r.choice(len(rows), n, replace=False):
            i, t = rows[j], cols[j]
            U2 = U.copy(); fut = ~np.isnan(U2[i, t:]); U2[i, t:][fut] = r.uniform(0, 100, fut.sum())
            P2 = preds_matrix(predict_fn, U2, 0, U2.shape[1])
            S2, _ = select(P2, U2, np.array([t]), *SEL)
            worst = max(worst, abs(P2["ml"][i, t] - base["P"]["ml"][i, t]), abs(S2[i, t] - base["S"][i, t]))
        return worst

    chart_dirs = {"Azure": os.path.join(B, "azure_v2_5vm")}
    chart_dirs.update({w: os.path.join(B, SYN[w], "seed_11") for w in CHART[1:]})
    old = pd.read_csv(os.path.join(OUT, "mae.csv")).set_index("workload")
    rf = pd.read_csv(os.path.join(OUT, "mae_rf.csv"))
    cases = pd.read_csv(os.path.join(OUT, "cases.csv"))
    rows = []
    for w, d in chart_dirs.items():
        r = test_case(fn, d)
        assert leak_check(fn, d) < 1e-9, f"{w} 有偷看未來"
        prev = r["err"]["prev"].mean()
        row = dict(workload=w, previous_slot_mae=round(prev, 3),
                   per_workload_best=old.loc[w, "ml_mae"],
                   rf_universal_old=rf[(rf.workload == w) & (rf.version == "rf_universal")].ml_mae.iloc[0],
                   univ_ml=round(r["err"]["ml"].mean(), 3), univ_select=round(r["err"]["select"].mean(), 3),
                   trend_only=round(r["err"]["trend"].mean(), 3), select_used_ml_share=round(r["used_ml"], 3),
                   evaluated_records=int(r["life"].sum()))
        rows.append(row)
        pdir = os.path.join(OUT, "predictions", w)
        for key, M in (("univ_ml", r["P"]["ml"]), ("univ_select", r["S"])):
            out = []
            for i, v in enumerate(r["vms"].itertuples()):
                for t in range(int(v.start_slot), int(v.end_slot)):
                    out.append((v.vm_id, t, round(M[i, t] / 100 * v.capacity, 3)))
            pd.DataFrame(out, columns=["vm_id", "target_time_slot", "predicted_cpu_mips"]).to_csv(
                os.path.join(pdir, f"{key}.csv"), index=False, lineterminator="\n")
            cases.loc[cases.case == w, key] = os.path.relpath(os.path.join(pdir, f"{key}.csv"), repo)
    res = pd.DataFrame(rows)
    for c in ["per_workload_best", "rf_universal_old", "univ_ml", "univ_select", "trend_only"]:
        res[c + "_impr_%"] = ((res.previous_slot_mae - res[c]) / res.previous_slot_mae * 100).round(2)
    res.to_csv(os.path.join(OUT, "mae_univ.csv"), index=False)
    cases.to_csv(os.path.join(OUT, "cases.csv"), index=False, lineterminator="\n")
    log("圖用測資（MIPS MAE）：\n" + res.to_string(index=False))

    # ---------- 更多測資（新模型沒看過的所有種子）
    extra_dirs = {"Azure": [os.path.join(B, "azure_v2_5vm"), os.path.join(B, "azure_v2_50vm")]}
    for w in ["Periodic", "Steady", "Bursty"]:
        extra_dirs[w] = [os.path.join(B, SYN[w], f"seed_{s}") for s in (11, 22, 33)]
    for w in ["Stress-Ramp", "Stress-Sudden"]:
        extra_dirs[w] = [os.path.join(B, SYN[w], f"seed_{s}") for s in (11, 22, 33)] + \
                        [os.path.join(args.stress_test, SYN[w], f"seed_{s}") for s in (44, 55, 66)]
    ext = []
    for w, ds in extra_dirs.items():
        errs = {m: [] for m in METHODS + ["select"]}
        for d in ds:
            r = test_case(fn, d)
            for m in errs:
                errs[m].append(r["err"][m])
        e = {m: np.concatenate(v).mean() for m, v in errs.items()}
        ext.append(dict(workload=w, n_cases=len(ds), records=len(np.concatenate(errs["prev"])),
                        prev=round(e["prev"], 3), univ_ml=round(e["ml"], 3), univ_select=round(e["select"], 3),
                        ml_impr_pct=round((e["prev"] - e["ml"]) / e["prev"] * 100, 2),
                        select_impr_pct=round((e["prev"] - e["select"]) / e["prev"] * 100, 2)))
    edf = pd.DataFrame(ext)
    edf.to_csv(os.path.join(OUT, "univ_extra_tests.csv"), index=False)
    log("所有未見過的測資（合併）：\n" + edf.to_string(index=False))

    # ---------- 4. 留一類測試
    loo = []
    for h in CHART:
        Wl, yl = pooled(final, drop=(h,))
        ml_ = build_model(family, params, args.seed).fit(FEATS[fs](Wl), yl - Wl[:, -1])
        fl = make_predict_fn(ml_, fs)
        errs = {m: [] for m in METHODS + ["select"]}
        for d in extra_dirs[h]:
            r = test_case(fl, d)
            for m in errs:
                errs[m].append(r["err"][m])
        e = {m: np.concatenate(v).mean() for m, v in errs.items()}
        full = edf.set_index("workload").loc[h]
        loo.append(dict(held_out=h, prev=round(e["prev"], 3),
                        seen_ml=full.univ_ml, unseen_ml=round(e["ml"], 3),
                        seen_select=full.univ_select, unseen_select=round(e["select"], 3),
                        unseen_ml_impr_pct=round((e["prev"] - e["ml"]) / e["prev"] * 100, 2),
                        unseen_select_impr_pct=round((e["prev"] - e["select"]) / e["prev"] * 100, 2)))
        log(f"留一類 {h}: 上一格 {e['prev']:.3f}  ML {e['ml']:.3f}  選擇 {e['select']:.3f}")
    ldf = pd.DataFrame(loo)
    ldf.to_csv(os.path.join(OUT, "univ_leave_one_out.csv"), index=False)
    log("留一類測試：\n" + ldf.to_string(index=False))

    json.dump(dict(features=fs, family=family, params=params, target="delta", selector=dict(k=SEL[0], mode=SEL[1]),
                   train_seeds="100-159", val_seeds="160-169", final_seeds="100-169",
                   azure_rows=dict(select=args.azure_train, final=args.azure_final),
                   n_final=int(len(yf)), seconds=round(time.time() - t0)),
              open(os.path.join(OUT, "models_univ.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    log("完成")


if __name__ == "__main__":
    main()
