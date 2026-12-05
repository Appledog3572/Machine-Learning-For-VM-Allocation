#!/usr/bin/env python3
"""
第 16 節的實驗：「預測要怎樣才能讓放置變好」。全部用 Python 複本（sim_py.py 與 CloudSim 120 次逐筆一致；
mig_py.py 關掉遷移時與 sim_py.py 120 次一致）。加壓測資用 make_pressure_cases.py。

  python placement_study.py upper-bound   # B 的 20 組 + 加壓 8 組：上一格 / ML / 完美預測 / 簡單安全係數
  python placement_study.py sweep         # 加壓 40 組，不遷移：各估計方法 × 安全係數 0.95–1.45 的取捨曲線
  python placement_study.py migration     # 加壓 40 組 + B 的 20 組：FF、BF、prev、ML、完美預測，有無遷移
  python placement_study.py mig-sweep     # 加壓 40 組，有遷移：安全係數取捨（含「訓練時看過加壓型態」的模型）
  python placement_study.py all

需要：models/universal_v2.joblib、models/universal_peak1h.joblib；
mig-sweep / migration 另需 models/universal_v2_press.joblib、models/universal_peak1h_press.joblib
（用 python placement_study.py train-press 產生：在原訓練資料外加入加壓產生器種子 100–139，與測試的 1–40 不重疊）。
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd

import make_pressure_cases as MPC
import mig_py as M
import predict_universal as PU
import sim_py as S

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(HERE, "placement_study")
PRESS = os.path.join(OUT, "pressure_data")
MODELS = os.path.join(HERE, "models")


def group(c):
    if c.startswith("peak"): return "B: Azure peak (12)"
    if "ramp" in c: return "B: Stress-Ramp (3)"
    if "sudden" in c: return "B: Stress-Sudden (3)"
    return "B: Azure 5/50"


def b_cases():
    cc = pd.read_csv(os.path.join(HERE, "c_compare", "cases.csv"))
    return [(group(c.case), os.path.join(REPO, c.data)) for c in cc.itertuples()]


def press_cases(n):
    ensure_pressure(n)
    return [("Pressure", os.path.join(PRESS, f"seed_{s}")) for s in range(1, n + 1)]


def ensure_pressure(n):
    for s in range(1, n + 1):
        d = os.path.join(PRESS, f"seed_{s}")
        if not os.path.exists(os.path.join(d, "workload.csv")):
            MPC.make(s, d)


def preds(bundle, d):
    df, _, _ = PU.predict(bundle, d)
    return {(r.vm_id, int(r.target_time_slot)): r.predicted_cpu_mips for r in df.itertuples()}


def simple(d):
    hosts, vms, act = S.load_case(d)
    prev, hmax, pk = {}, {}, {}
    for v in vms.itertuples():
        for t in range(v.start_slot, v.end_slot):
            prev[(v.vm_id, t)] = act[(v.vm_id, t - 1)]
            hmax[(v.vm_id, t)] = max(act[(v.vm_id, u)] for u in range(t - 12, t))
            pk[(v.vm_id, t)] = max(act[(v.vm_id, u)] for u in range(t, min(t + 12, v.end_slot)))
    return act, prev, hmax, pk


def load(name):
    return joblib.load(os.path.join(MODELS, name))


def _row(g, d, m, k, r):
    return dict(group=g, case=os.path.basename(d), method=m, k=k, **{x: r.get(x, 0) for x in
                ["high_load_slots", "host_slots", "rejected", "vms", "migrations", "avg_hosts_in_use"]})


# ---------------------------------------------------------------- 實驗
def _upper(arg):
    g, d = arg
    bn, bp = load("universal_v2.joblib"), load("universal_peak1h.joblib")
    act, prev, hmax, pk = simple(d)
    out = []
    for m, pol, pr in [("first-fit", "first-fit", None), ("best-fit", "best-fit", None), ("load-prev", "load-prev", None),
                       ("prev x1.15", "load-ml", {k: v * 1.15 for k, v in prev.items()}),
                       ("prev x1.25", "load-ml", {k: v * 1.25 for k, v in prev.items()}),
                       ("hist-max12", "load-ml", hmax), ("ml-next", "load-ml", preds(bn, d)),
                       ("ml-peak1h", "load-ml", preds(bp, d)), ("oracle-next", "load-ml", act),
                       ("oracle-peak1h", "load-ml", pk)]:
        out.append(_row(g, d, m, 1.0, S.simulate(d, pol, pr)))
    return out


def _sweep(arg):
    g, d = arg
    bn, bp = load("universal_v2.joblib"), load("universal_peak1h.joblib")
    act, prev, hmax, _ = simple(d)
    P = {"prev": prev, "hist-max12": hmax, "ml-next": preds(bn, d), "ml-peak1h": preds(bp, d)}
    out = [_row(g, d, p, 1.0, S.simulate(d, p)) for p in ("first-fit", "best-fit")]
    for m, pr in P.items():
        for k in np.round(np.arange(0.95, 1.46, 0.05), 2):
            out.append(_row(g, d, m, k, S.simulate(d, "load-ml", {a: b * k for a, b in pr.items()})))
    return out


def _migration(arg):
    g, d = arg
    hosts, vms, act = S.load_case(d)
    pu, pt = preds(load("universal_v2.joblib"), d), preds(load("universal_v2_press.joblib"), d)
    out = []
    for mig in (False, True):
        for name, kw in [("first-fit", dict(est_kind="prev", placement="first-fit")),
                         ("best-fit", dict(est_kind="prev", placement="best-fit")), ("prev", dict(est_kind="prev")),
                         ("ML (universal v2)", dict(est_kind="pred", pred=pu)),
                         ("ML (trained incl. pressure type)", dict(est_kind="pred", pred=pt)),
                         ("perfect next", dict(est_kind="pred", pred=act))]:
            out.append(dict(_row(g, d, name, 1.0, M.simulate(d, migrate=mig, **kw)), migrate=mig))
    return out


def _mig_sweep(arg):
    g, d = arg
    hosts, vms, act = S.load_case(d)
    P = {"ML next (universal v2)": preds(load("universal_v2.joblib"), d),
         "ML peak 1h (universal)": preds(load("universal_peak1h.joblib"), d),
         "ML next (trained incl. pressure type)": preds(load("universal_v2_press.joblib"), d),
         "ML peak 1h (trained incl. pressure type)": preds(load("universal_peak1h_press.joblib"), d)}
    out = [_row(g, d, "perfect next", 1.0, M.simulate(d, "pred", act))]
    for k in (0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2):
        out.append(_row(g, d, "prev (reactive)", k, M.simulate(d, "prev", k=k)))
        for m, pr in P.items():
            out.append(_row(g, d, m, k, M.simulate(d, "pred", pr, k=k)))
    return out


def run(fn, cases, name, jobs):
    with ProcessPoolExecutor(jobs) as ex:
        res = [x for o in ex.map(fn, cases) for x in o]
    d = pd.DataFrame(res)
    d.to_csv(os.path.join(OUT, f"{name}_runs.csv"), index=False)
    keys = [c for c in ("group", "migrate", "method", "k") if c in d.columns]
    g = d.groupby(keys, sort=False).agg(high=("high_load_slots", "sum"), slots=("host_slots", "sum"),
                                        rej=("rejected", "sum"), vms=("vms", "sum"), mig=("migrations", "sum"),
                                        hosts=("avg_hosts_in_use", "mean")).reset_index()
    g["high_load_pct"] = g.high / g.slots * 100
    g["reject_pct"] = g.rej / g.vms * 100
    g.round(4).to_csv(os.path.join(OUT, f"{name}_summary.csv"), index=False)
    print(f"== {name}\n" + g.round(3).to_string(index=False), flush=True)


def train_press():
    """在通用模型的訓練資料外，加入加壓產生器種子 100–139（約 1.3 萬筆）重新訓練下一格與一小時最高值兩個模型。"""
    import cml_common as C
    import univ as U
    import univ_peak as UP
    from train import build_model
    train_dir = os.path.join(OUT, "pressure_train")
    for s in range(100, 140):
        if not os.path.exists(os.path.join(train_dir, f"seed_{s}", "workload.csv")):
            MPC.make(s, os.path.join(train_dir, f"seed_{s}"))
    gen_root = os.environ.get("GEN_UNIV")
    if not gen_root:
        raise SystemExit("請設定 GEN_UNIV=<B 產生器種子 100–169 的資料夾>（見 TECHNICAL.md 15.6）")
    rng = np.random.default_rng(42)
    data = C.load_data(os.path.join(HERE, "azure_subset", "cpu_readings.csv"), os.path.join(HERE, "azure_subset", "vms.csv"))
    ids = {l.strip() for l in open(os.path.join(HERE, "b_azure_ids.txt"), encoding="utf-8") if l.strip()}
    keep = ~data["vms"]["orig_vmid"].isin(ids).to_numpy()
    Ua, Ya = data["avg_f"][keep], data["avg"][keep]
    gen = lambda n: [os.path.join(gen_root, U.SYN[n], f"seed_{s}") for s in range(100, 170)]
    press = [os.path.join(train_dir, f"seed_{s}") for s in range(100, 140)]
    for src, dst, xy, team, extra in [
        ("universal_v2.joblib", "universal_v2_press.joblib", lambda: U.windows_xy(Ua, Ya, np.arange(U.WIN, Ua.shape[1])),
         U.team_xy, {}),
        ("universal_peak1h.joblib", "universal_peak1h_press.joblib",
         lambda: UP.peak_xy(Ua, Ya, np.arange(U.WIN, Ua.shape[1] - 12), 12), lambda f: UP.team_peak_xy(f, 12), {})]:
        parts = [U.sample(*xy(), 70000, rng)] + [team(gen(n)) for n in U.SYN] + [U.sample(*team(press), 13000, rng)]
        W = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
        b = load(src)
        m = build_model(b["model_name"], b["params"], 42).fit(U.FEATS[b["features"]](W), y - W[:, -1])
        joblib.dump(dict(b, model=m, n_train=int(len(y)), note="+pressure seeds 100-139"),
                    os.path.join(MODELS, dst), compress=3)
        print("寫出", dst, len(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["upper-bound", "sweep", "migration", "mig-sweep", "train-press", "all"])
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.what == "train-press":
        return train_press()
    if a.what in ("upper-bound", "all"):
        run(_upper, b_cases() + press_cases(8), "upper_bound", a.jobs)
    if a.what in ("sweep", "all"):
        run(_sweep, press_cases(40), "sweep", a.jobs)
    if a.what in ("migration", "all"):
        run(_migration, b_cases() + press_cases(40), "migration", a.jobs)
    if a.what in ("mig-sweep", "all"):
        run(_mig_sweep, press_cases(40), "mig_sweep", a.jobs)


if __name__ == "__main__":
    main()
