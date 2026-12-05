#!/usr/bin/env python3
"""
Alelyani (2026) 改編重現的完整實驗：分類器評估 + 排程比較 + 消融實驗。

用法（ml_prediction 資料夾）：
  python alelyani_repro/run_repro.py --peak-model models/peak1h_repro.joblib --seeds 100 101 102 103 104
  先訓練排除排程用 VM 的一小時最高值模型（避免偷看）：
  python univ_peak.py --gen <gen_univ> --exclude-ids alelyani_repro/exclude_ids.txt --out-model models/peak1h_repro.joblib
  畫圖：python alelyani_repro/plot_repro.py
輸出：alelyani_repro/results/ 下的 classifier.csv、scheduling_runs.csv、scheduling_summary.csv
"""
import argparse
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import classifier as K
import consolidation_sim as CS
import jobs as J
import univ as UV

N_JOBS, HORIZON, N_PM, K_SLOTS = 1800, 576, 100, 1


def peak_estimates(jb, mats, bundle):
    """每個工作每格的「接下來一小時最高 CPU」預測（核心數），只用該格之前 12 格。"""
    fn = UV.make_predict_fn(bundle["model"], bundle["features"])
    W, idx = [], []
    for j in jb.itertuples():
        a = mats["avg_cpu"][j.row]
        for k in range(1, j.length):
            s = j.offset + k
            W.append(a[s - 12:s]); idx.append((j.Index, k))
    P = fn(np.array(W))
    out = [np.zeros(L) for L in jb.length]
    for (i, k), v in zip(idx, P):
        out[i][k] = v * jb.cores.iloc[i] / 100
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peak-model", default="models/peak1h_repro.joblib")
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    ids, mats, meta = J.load_azure()
    sp = J.split_vms(ids, 0)
    rng = np.random.default_rng(1)

    # ---------- 分類器（只用 40% 的 VM）
    JB = {k: J.make_jobs(sp[k], mats, meta, n, 10 ** 6, rng) for k, n in [("train", 2100), ("val", 300), ("test", 600)]}
    lab = K.Labeler(0).fit(J.label_features(JB["train"], mats))
    Y = {k: lab.predict(J.label_features(v, mats)) for k, v in JB.items()}
    cls_rows, models = [], {}
    for k in [1, 3, 12]:
        X = {s: J.early_features(v, mats, k) for s, v in JB.items()}
        for name, ae in [("AE+SVM", True), ("SVM only", False)]:
            m = K.AESVM(seed=0, use_ae=ae).fit(np.vstack([X["train"], X["val"]]), np.concatenate([Y["train"], Y["val"]]))
            p = m.predict(X["test"])
            pr, rc, f1, _ = precision_recall_fscore_support(Y["test"], p, average="macro", zero_division=0)
            cls_rows.append(dict(first_slots=k, minutes=5 * k, model=name, precision=pr, recall=rc, f1=f1,
                                 accuracy=accuracy_score(Y["test"], p)))
            models[(k, name)] = m
    pd.DataFrame(cls_rows).round(4).to_csv(os.path.join(args.out, "classifier.csv"), index=False)
    pd.DataFrame([dict(type=t, max_cpu=c[0], mean_cpu=c[1], p95_max_cpu=c[2], mem_gb=c[3], log_len=c[4])
                  for t, c in sorted(lab.centers.items())]).round(3).to_csv(os.path.join(args.out, "type_centers.csv"), index=False)
    print(pd.DataFrame(cls_rows).round(3).to_string(index=False), flush=True)
    clf = models[(K_SLOTS, "AE+SVM")]
    peak_bundle = joblib.load(args.peak_model)

    # ---------- 排程（另外 60% 的 VM）
    runs = []
    for seed in args.seeds:
        r = np.random.default_rng(seed)
        jb = J.make_jobs(sp["sched"], mats, meta, N_JOBS, HORIZON, r)
        U = [J.series(j, mats) * j.cores / 100 for j in jb.itertuples()]
        t_oracle = lab.predict(J.label_features(jb, mats))
        t_ml = clf.predict(J.early_features(jb, mats, K_SLOTS))
        t_rand = r.permutation(t_ml)
        t_one = np.ones(len(jb), int)
        peak = peak_estimates(jb, mats, peak_bundle)
        cases = [
            ("Baseline", "MFFA (literal: least-loaded of all PMs)", "least-loaded-all", None, t_one, None),
            ("Baseline", "MFFA (least-loaded of active PMs)", "least-loaded-active", None, t_one, None),
            ("Baseline", "First-fit + threshold", "first-fit", None, t_one, None),
            ("Baseline", "MBFA (best-fit + threshold)", "best-fit", None, t_one, None),
            ("Baseline", "Round robin + threshold", "round-robin", None, t_one, None),
            ("Baseline", "Sercon", "first-fit", "sercon", t_one, None),
            ("Alelyani", "Alelyani, literal Alg. 1 (all PMs), ML types", "least-loaded-all", "alelyani", t_ml, None),
            ("Alelyani", "Alelyani (active PMs), ML types", "least-loaded-active", "alelyani", t_ml, None),
            ("Ablation", "Alelyani, perfect types", "least-loaded-active", "alelyani", t_oracle, None),
            ("Ablation", "Alelyani, random types", "least-loaded-active", "alelyani", t_rand, None),
            ("Ablation", "Alelyani, no types (all type 1)", "least-loaded-active", "alelyani", t_one, None),
            ("Ours", "Alelyani, ML types + 1-hour peak estimates", "least-loaded-active", "alelyani", t_ml, peak),
            ("Ours", "MBFA + 1-hour peak estimates", "best-fit", None, t_one, peak),
        ]
        for grp, name, rule, cons, types, est in cases:
            res = CS.Sim(jb, U, N_PM, types=types, est_override=est).run(rule, cons, classify_after=K_SLOTS)
            runs.append(dict(seed=seed, group=grp, algorithm=name, type_acc=float((types == t_oracle).mean()), **res))
            print(f"[{time.time() - t0:5.0f}s] seed {seed} {name}: {res['energy_kwh']:.1f} kWh, "
                  f"{res['avg_active_pms']:.1f} PMs, mig {res['migrations']}, over {res['overloaded_pm_slots']}", flush=True)
    d = pd.DataFrame(runs)
    d.to_csv(os.path.join(args.out, "scheduling_runs.csv"), index=False)
    cols = ["energy_kwh", "avg_active_pms", "AUR_cpu", "overloaded_pm_slots", "underloaded_avg", "SLATAH", "PDM",
            "SLAv", "migrations", "rejected", "type_acc"]
    s = d.groupby(["group", "algorithm"], sort=False)[cols].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.to_csv(os.path.join(args.out, "scheduling_summary.csv"))
    print(d.groupby(["group", "algorithm"], sort=False)[cols].mean().to_string(float_format=lambda v: f"{v:.4g}"))
    print(f"完成 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
