#!/usr/bin/env python3
"""
CloudSim 遷移版（sim_migration/）的對照資料：把 Python 模擬（host_ml.run）的結果逐筆準備好，讓 Java / CloudSim
跑同樣的情境、同樣的方法後直接比對「每一次遷移」與「高負載格數」。

產生的東西都放在 OUT（預設 ../sim_migration）底下：
  models/host_rf.txt.gz              主機 ML（隨機森林，models/host_ml_best.joblib）匯出成 Java 讀得懂的純文字
  testdata/scenarios/<split>/<type>/<case>/   hosts.csv、vms.csv、workload.csv（複製）+ pred_pkc100.csv（ML 一小時峰值 ×1）
  testdata/jobs.csv                  每一列 = 一個情境 × 一種方法（共 4 種，見 METHODS），寫好 Java 要用的參數
  testdata/python_reference.csv      Python 的結果（vms、rejected、host_slots、high_load_slots、migrations、avg_hosts_in_use）
  testdata/python_moves.csv          Python 每一次遷移（job, slot, vm_id, from_host, to_host）
  testdata/clf_probe.csv             分類器探針：Python 算出的 22 個特徵（float32）與機率，給 Java 單元測試逐位元比對

用法：
  python cloudsim_migration_ref.py export-model
  python cloudsim_migration_ref.py data  --n 20            # test1–3 × 8 型別 × 前 n 個情境
  python cloudsim_migration_ref.py ref   --jobs 2          # 跑 Python 對照（約 5 分鐘）
  python cloudsim_migration_ref.py probe --n 2             # test1 每型別 n 個情境的分類器探針（每 7 筆留 1）
"""
import argparse
import gzip
import os
import shutil

os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd

import host_ml as HM

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "sim_migration"))
TD = os.path.join(OUT, "testdata")
SPLITS = ("test1", "test2", "test3")

# 比較的四種方法。id: (中文名稱, Python 參數, Java 參數)
#   Python：host_ml.run(ctx, est="prev", **kw)；migrate 預設 True（等超載再遷移 = trigger "est" + est "prev"）
#   Java：policy、predictions（"pkc100" = 情境資料夾裡的 pred_pkc100.csv，ML 一小時峰值 ×1）、
#         migrate（off | threshold | classifier）、tau
METHODS = {
    "mlp1":     ("ML×1 不遷移", dict(pest="pkc", kp=1.0, migrate=False),
                 dict(policy="load-ml", predictions="pkc100")),
    "mlp1_mig": ("ML×1 + 等超載再遷移", dict(pest="pkc", kp=1.0),
                 dict(policy="load-ml", predictions="pkc100", migrate="threshold")),
    "mlp1_clf": ("ML×1 + 主機 ML τ=0.2", dict(pest="pkc", kp=1.0, trigger="clf", tau=0.2),
                 dict(policy="load-ml", predictions="pkc100", migrate="classifier", tau=0.2)),
    "lp_mig":   ("傳統作法：上一格放置 + 等超載再遷移", dict(), dict(policy="load-prev", migrate="threshold")),
}


# ---------------------------------------------------------------- 模型匯出
def export_model():
    m = HM._best_clf()
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    path = os.path.join(OUT, "models", "host_rf.txt.gz")
    n_nodes = 0
    with gzip.open(path, "wt", encoding="ascii", newline="\n") as f:
        f.write("# random forest exported from ml_prediction/models/host_ml_best.joblib by cloudsim_migration_ref.py\n")
        f.write("# per node: feature threshold left right p1   (leaf: feature=-1, p1 = P(overload) of that leaf)\n")
        f.write(f"features {len(HM.FEATS)} {' '.join(HM.FEATS)}\n")
        f.write(f"trees {len(m.estimators_)}\n")
        for e in m.estimators_:
            t = e.tree_
            f.write(f"tree {t.node_count}\n")
            for i in range(t.node_count):
                leaf = t.children_left[i] == -1
                p1 = float(t.value[i, 0, 1]) if leaf else 0.0
                f.write(f"{-1 if leaf else int(t.feature[i])} {repr(float(t.threshold[i])) if not leaf else '0'} "
                        f"{int(t.children_left[i])} {int(t.children_right[i])} {repr(p1)}\n")
            n_nodes += t.node_count
    print(f"{path}: {len(m.estimators_)} 棵樹、{n_nodes} 個節點，{os.path.getsize(path) / 1e6:.1f} MB")
    # 用匯出的檔案在 Python 重算一次，確認和 sklearn 逐位元相同
    X = np.load(os.path.join(HM.OUT, "host_ml_val.npz"))["data"][:20000, :len(HM.FEATS)].astype(np.float32)
    p_ref = m.predict_proba(X)[:, 1]
    p_txt = predict_txt(load_txt(path), X)
    print("匯出檔重算機率與 sklearn 完全相同的比例：", float(np.mean(p_ref == p_txt)))


def load_txt(path):
    trees, cur = [], None
    with gzip.open(path, "rt", encoding="ascii") as f:
        for line in f:
            if line.startswith("#") or line.startswith("features") or line.startswith("trees"):
                continue
            if line.startswith("tree "):
                cur = []
                trees.append(cur)
                continue
            a = line.split()
            cur.append((int(a[0]), float(a[1]), int(a[2]), int(a[3]), float(a[4])))
    return trees


def predict_txt(trees, X):
    out = np.zeros(len(X))
    for r in range(len(X)):
        acc = 0.0
        for t in trees:
            i = 0
            while t[i][0] >= 0:
                i = t[i][2] if float(X[r, t[i][0]]) <= t[i][1] else t[i][3]
            acc += t[i][4]
        out[r] = acc / len(trees)
    return out


# ---------------------------------------------------------------- 測資
def cases(n):
    return [(sp, t, d) for sp in SPLITS for t, d in HM.folders(sp, n)]


def _case_dir(sp, t, d):
    return os.path.join(TD, "scenarios", sp, t, os.path.basename(d))


def _data_one(arg):
    sp, t, d = arg
    dst = _case_dir(sp, t, d)
    os.makedirs(dst, exist_ok=True)
    for f in ("hosts.csv", "vms.csv", "workload.csv"):
        shutil.copyfile(os.path.join(d, f), os.path.join(dst, f))
    ctx = HM.Ctx(d, need=("pkc",))
    rows = []
    for v in ctx.vms.itertuples():
        for s in range(int(v.start_slot), int(v.end_slot)):
            rows.append(f"{v.vm_id},{s},{repr(float(ctx.P['pkc'][(v.vm_id, s)]))}")
    with open(os.path.join(dst, "pred_pkc100.csv"), "w", newline="\n") as f:
        f.write("vm_id,target_time_slot,predicted_cpu_mips\n" + "\n".join(rows) + "\n")
    return len(rows)


def data(n, jobs=2):
    cs = cases(n)
    with ProcessPoolExecutor(jobs) as ex:
        total = sum(ex.map(_data_one, cs, chunksize=4))
    rows = []
    for sp, t, d in cs:
        rel = os.path.relpath(_case_dir(sp, t, d), OUT).replace(os.sep, "/")
        for mid, (zh, _, j) in METHODS.items():
            pred = j.get("predictions", "")
            if pred == "pkc100":
                pred = rel + "/pred_pkc100.csv"
            rows.append(dict(job=f"{sp}/{t}/{os.path.basename(d)}/{mid}", split=sp, type=t, case=os.path.basename(d),
                             method=mid, method_zh=zh, data=rel, policy=j["policy"], predictions=pred,
                             migrate=j.get("migrate", "off"), migrate_est="prev", migrate_k=1.0,
                             tau=j.get("tau", ""), cooldown=HM.COOLDOWN))
    pd.DataFrame(rows).to_csv(os.path.join(TD, "jobs.csv"), index=False, lineterminator="\n")
    print(f"{len(cs)} 個情境、{len(rows)} 個工作；ML 預測 {total} 列")


def _ref_one(arg):
    sp, t, d = arg
    ctx = HM.Ctx(d, need=("pkc",))
    clf = HM._best_clf()
    out, mv = [], []
    for mid, (_, kw, _) in METHODS.items():
        kw = dict(kw)
        moves = []
        if kw.get("trigger") == "clf":
            kw["clf"] = clf
        r = HM.run(ctx, est="prev", moves=moves, **kw)
        job = f"{sp}/{t}/{os.path.basename(d)}/{mid}"
        out.append(dict(job=job, vms=r["vms"], rejected=r["rejected"], host_slots=r["host_slots"],
                        high_load_slots=r["high_load_slots"], migrations=r["migrations"],
                        avg_hosts_in_use=repr(float(r["avg_hosts_in_use"]))))
        mv += [dict(job=job, slot=s, vm_id=v, from_host=a, to_host=b) for s, v, a, b in moves]
    return out, mv


def ref(n, jobs=2):
    cs = cases(n)
    res, mvs = [], []
    with ProcessPoolExecutor(jobs) as ex:
        for i, (o, m) in enumerate(ex.map(_ref_one, cs, chunksize=2)):
            res += o
            mvs += m
            if (i + 1) % 40 == 0:
                print(f"{i + 1}/{len(cs)}", flush=True)
    pd.DataFrame(res).to_csv(os.path.join(TD, "python_reference.csv"), index=False, lineterminator="\n")
    pd.DataFrame(mvs, columns=["job", "slot", "vm_id", "from_host", "to_host"]).to_csv(
        os.path.join(TD, "python_moves.csv"), index=False, lineterminator="\n")
    df = pd.DataFrame(res)
    df["method"] = df.job.str.split("/").str[-1]
    df["split"] = df.job.str.split("/").str[0]
    df["type"] = df.job.str.split("/").str[1]
    g = df.groupby(["split", "method", "type"], sort=False).agg(high=("high_load_slots", "sum"),
                                                                 slots=("host_slots", "sum"),
                                                                 mig=("migrations", "sum")).reset_index()
    g["rate"] = g.high / g.slots * 100
    s = g.groupby(["split", "method"], sort=False).agg(rate=("rate", "mean"), mig=("mig", "sum")).reset_index()
    print(s.pivot(index="method", columns="split", values="rate").round(4).to_string())


def probe(n):
    clf = HM._best_clf()
    rows = []
    for sp, t, d in [c for c in cases(n) if c[0] == "test1"]:
        ctx = HM.Ctx(d, need=("pkc",))
        for mid in ("mlp1_clf",):
            kw = dict(METHODS[mid][1])
            kw["clf"] = clf
            plog = []
            HM.run(ctx, est="prev", plog=plog, **kw)
            for s, hids, members, F, p in plog:
                for hid, m, f, pp in zip(hids, members, F, p):
                    rows.append([f"{sp}/{t}/{os.path.basename(d)}", s, hid, ";".join(m)]
                                + [repr(float(x)) for x in f] + [repr(float(pp))])
    rows = rows[::7]   # 每 7 筆留 1 筆（約 2,900 筆），單元測試夠用、檔案不會太大
    cols = ["case", "slot", "host_id", "members"] + HM.FEATS + ["p"]
    pd.DataFrame(rows, columns=cols).to_csv(os.path.join(TD, "clf_probe.csv"), index=False, lineterminator="\n")
    print(f"{len(rows)} 筆探針")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["export-model", "data", "ref", "probe"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(TD, exist_ok=True)
    if a.what == "export-model":
        export_model()
    elif a.what == "data":
        data(a.n, a.jobs)
    elif a.what == "ref":
        ref(a.n, a.jobs)
    else:
        probe(a.n)


if __name__ == "__main__":
    main()
