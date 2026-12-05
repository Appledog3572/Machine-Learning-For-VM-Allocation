#!/usr/bin/env python3
"""
第 20 節：主機層級 ML（預測「這台主機下一格會不會 > 85%」），用多種資料型別訓練、多種模型比較。

和第 19 節 host_clf.py 的差別：
  - 特徵只用「主機上各台 VM 過去 12 格的實際負載」與主機狀態，不再使用 VM 層級 ML 模型的預測
    （那些 VM 模型看過 Azure 與 B 種子 100–169，會讓測試不乾淨；也讓「ML 吃了什麼」更單純）
  - 訓練資料 = 8 種型別（make_type_scenarios.py）各 100,000 筆，筆數相同
  - 比較 4 種模型：邏輯迴歸、隨機森林、梯度提升樹（GBDT）、神經網路（MLP），只保留最好的一個

一「筆」= 某個情境、某個時段、某台主機（或假設的 VM 組合）的 22 個特徵 + 標籤 y（當格實際負載 > 85% 為 1）。

模擬規則與 mig_py.py 相同（D 的 85% 放置規則、冷卻 6 格、每主機每格最多搬 1 台、遷移當格生效、不計遷移成本）。
trigger="clf"：主機 P(超載) > tau 才遷移；挑「搬走後 P ≤ tau」中估計最小的 VM（沒有就挑搬走後 P 最小者）；
目標主機仍用估計值規則（加入後 ≤ 85% 且最接近 85%）。

用法：
  python host_ml.py check
  python host_ml.py collect --split train --n 50          # 每型別 50 組情境 × 3 種策略
  python host_ml.py collect --split val --n 12
  python host_ml.py train                                  # 每型別抽 100,000 筆，訓練 4 種模型，算各型別 AP
  python host_ml.py select                                 # 在驗證情境上模擬，選最佳模型與門檻 tau
  python host_ml.py test --split test1 --n 20              # 四種方法的 Python 結果（和 CloudSim 比較的同一組）
"""
import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # 多程序平行時避免 OpenMP 互搶
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd

import make_type_scenarios as MT
import mig_py as M
import sim_py as S

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
OUT = os.path.join(HERE, "placement_study")
TYPES_DIR = os.path.join(OUT, "types")
THR, COOLDOWN = 0.85, 6
FEATS = ["agg_last", "agg_mean", "agg_max", "agg_min", "agg_std", "agg_max3", "delta1", "slope3", "slope12",
         "headroom", "sum_vm_max", "sum_vm_p75", "peak_gap", "max_vm_rise", "frac_rising", "max_vm_share",
         "vm_util_last", "frac_hot_vms", "n_vms", "pe_frac", "frac_new", "mean_corr"]
FEATS_ZH = {"agg_last": "主機上一格負載（佔容量）", "agg_mean": "主機 12 格平均負載", "agg_max": "主機 12 格最高負載",
            "agg_min": "主機 12 格最低負載", "agg_std": "主機 12 格負載標準差", "agg_max3": "主機最近 3 格最高負載",
            "delta1": "主機負載最近一格變化", "slope3": "主機最近 3 格斜率", "slope12": "主機 12 格斜率",
            "headroom": "距 85% 還剩多少（0.85 − 上一格負載）", "sum_vm_max": "每台 VM 各取 12 格最高值後相加",
            "sum_vm_p75": "每台 VM 各取 12 格第 75 百分位後相加", "peak_gap": "上一項減去主機上一格負載",
            "max_vm_rise": "上升最快的 VM（最近 3 格漲幅）", "frac_rising": "正在上升的 VM 比例",
            "max_vm_share": "最大一台 VM 佔主機容量", "vm_util_last": "VM 平均使用率（佔 VM 自身容量）",
            "frac_hot_vms": "自身使用率 > 85% 的 VM 比例", "n_vms": "VM 台數", "pe_frac": "PE 使用比例",
            "frac_new": "5 格內剛到的 VM 比例", "mean_corr": "VM 之間 12 格負載的平均相關係數"}
X3 = np.arange(12) - 5.5


# ---------------------------------------------------------------- 情境
def model_preds(bundle, d):
    """VM 層級 ML 模型（一小時峰值）對情境資料夾 d 每台 VM、每個時段的預測（MIPS）。"""
    import univ as U
    fn = U.make_predict_fn(bundle["model"], bundle["features"])
    vms, Mx = U.case_matrix(d)
    P = U.preds_matrix(fn, Mx, 0, Mx.shape[1])["ml"]
    return {(v.vm_id, t): P[i, t] / 100 * v.capacity for i, v in enumerate(vms.itertuples())
            for t in range(int(v.start_slot), int(v.end_slot))}


class Ctx:
    def __init__(self, folder, need=()):
        self.folder = folder
        self.hosts, self.vms, self.act = S.load_case(folder)
        self.V = {v.vm_id: v for v in self.vms.itertuples()}
        self.idx = {v: i for i, v in enumerate(self.vms.vm_id)}
        wl = pd.read_csv(f"{folder}/workload.csv")
        self.s0 = int(wl.time_slot.min())
        self.X = np.zeros((len(self.vms), int(wl.time_slot.max()) - self.s0 + 1))
        self.X[wl.vm_id.map(self.idx).to_numpy(), wl.time_slot.to_numpy() - self.s0] = wl.actual_cpu_mips.to_numpy()
        self.cap = {v.vm_id: float(v.pes * v.mips_per_pe) for v in self.vms.itertuples()}
        self.P = {}
        if need:
            files = {"pk": "universal_peak1h.joblib",
                     "pkc": "universal_peak1h_d012.joblib"}   # pkc：Azure 只用第 0–2 天訓練的乾淨版
            for n in need:
                self.P[n] = model_preds(joblib.load(os.path.join(MODELS, files[n])), folder)

    def feats(self, members, s, cap, pes):
        a = s - 12 - self.s0
        ii = [self.idx[v] for v in members]
        H = self.X[ii, a:a + 12]
        vcap = np.array([self.cap[v] for v in members])
        agg = H.sum(0) / cap
        last = agg[-1]
        vmax = H.max(1)
        f = [last, agg.mean(), agg.max(), agg.min(), agg.std(), agg[-3:].max(), last - agg[-2], (agg[-1] - agg[-3]) / 2,
             float(X3 @ agg / (X3 @ X3)), THR - last]
        sm = vmax.sum() / cap
        f += [sm, np.percentile(H, 75, axis=1).sum() / cap, sm - last, ((H[:, -1] - H[:, -4]) / cap).max(),
              float((H[:, -1] > H[:, -3]).mean()), H[:, -1].max() / cap, H[:, -1].sum() / vcap.sum(),
              float((H[:, -1] / vcap > THR).mean()), len(members),
              sum(int(self.V[v].pes) for v in members) / pes,
              float(np.mean([int(self.V[v].start_slot) >= s - 5 for v in members]))]
        sd = H.std(1)
        ok = sd > 1e-9
        if ok.sum() >= 2:
            c = np.corrcoef(H[ok])
            f.append(float(c[np.triu_indices(int(ok.sum()), 1)].mean()))
        else:
            f.append(0.0)
        return f

    def label(self, members, s, cap):
        return int(sum(self.act[(v, s)] for v in members) > THR * cap)

    def label_h(self, members, s, cap, H):
        """當格起 H 格內（只算仍在的成員）任一格 > 85% → 1。H = 1 即 label()。"""
        for j in range(H):
            pres = [v for v in members if int(self.V[v].end_slot) > s + j]
            if pres and sum(self.act[(v, s + j)] for v in pres) > THR * cap:
                return 1
        return 0


# ---------------------------------------------------------------- 模擬
def run(ctx, est="prev", k=1.0, placement="est", migrate=True, trigger="est", clf=None, tau=0.5, log=False, rng=None,
        cf_per_slot=3, trace=None, pest=None, kp=1.0, pclf=None, ptau=0.5, horizons=(1,), moves=None, plog=None):
    """trace：若給一個 list，log=True 時會同步記下每筆的 (時段, 主機, 成員 VM, 種類)，只用來產生說明範例。
    pest：放置與挑目標主機用的估計值（None = 和 est 相同）。"prev" = 上一格 × kp（固定預留空間），
          "pk" = VM 一小時峰值預測 × kp（ML 峰值），"oracle" = 實際值。觸發遷移、挑要搬的 VM 仍用 est。
    pclf / ptau：放置時另外要求「加入後主機的 P(超載) ≤ ptau」（pclf 為主機分類器；None = 不用）。
    horizons：log=True 時每筆要記哪些時距的標籤（預設只有下一格）。
    moves / plog：若給 list，分別記下每次遷移 (時段, VM, 來源主機, 目標主機)，以及每次呼叫分類器的
          (時段, [主機], [成員 VM 清單], 特徵 float32, 機率)；只用來和 CloudSim 版逐筆對照。"""
    labs = lambda m, s, cap: [ctx.label(m, s, cap) if H == 1 else ctx.label_h(m, s, cap, H) for H in horizons]
    V, act = ctx.V, ctx.act
    H = [dict(id=h.host_id, cap=float(h.pes * h.mips_per_pe), pes=int(h.pes), free_pes=int(h.pes),
              free_ram=int(h.ram_mib), res=[]) for h in ctx.hosts.itertuples()]
    last_move, rows = {}, []
    rejected = migrations = high = total = used = 0
    vms = ctx.vms
    first, last = int(vms.start_slot.min()), int(vms.end_slot.max())
    arrivals = {}
    for i in sorted(range(len(vms)), key=lambda i: int(vms.start_slot.iloc[i])):
        arrivals.setdefault(int(vms.start_slot.iloc[i]), []).append(vms.vm_id.iloc[i])

    def e(vm, s):
        if est == "prev": return act[(vm, s - 1)] * k
        if est == "oracle": return act[(vm, s)]
        raise ValueError(est)

    def ep(vm, s):
        if pest is None: return e(vm, s)
        if pest == "prev": return act[(vm, s - 1)] * kp
        if pest == "pk": return ctx.P["pk"][(vm, s)] * kp
        if pest == "pkc": return ctx.P["pkc"][(vm, s)] * kp
        if pest == "oracle": return act[(vm, s)]
        raise ValueError(pest)

    def load(h, s, extra=None, minus=None):
        return sum(e(r, s) for r in h["res"] if r != minus) + (e(extra, s) if extra else 0)

    def loadp(h, s, extra=None):
        return sum(ep(r, s) for r in h["res"]) + (ep(extra, s) if extra else 0)

    def fits(h, v):
        return h["free_pes"] >= v.pes and h["free_ram"] >= v.ram_mib

    def move(vm, src, dst):
        v = V[vm]
        if src:
            src["res"].remove(vm); src["free_pes"] += int(v.pes); src["free_ram"] += int(v.ram_mib)
        dst["res"].append(vm); dst["free_pes"] -= int(v.pes); dst["free_ram"] -= int(v.ram_mib)

    def prob(combos, s, model=None):
        if not combos:
            return np.array([])
        F = np.array([ctx.feats(m, s, h["cap"], h["pes"]) for m, h in combos], dtype=np.float32)
        p = (model or clf).predict_proba(F)[:, 1]
        if plog is not None:
            plog.append((s, [h["id"] for _, h in combos], [list(m) for m, _ in combos], F, p))
        return p

    def pprob(combos, s):
        return prob(combos, s, model=pclf)

    def pick_target(vm, s, exclude=None):
        best, best_r, low, low_r = None, -1.0, None, float("inf")
        cand = []
        for h in H:
            if h is exclude or not fits(h, V[vm]):
                continue
            r = loadp(h, s, extra=vm) / h["cap"]
            cand.append((h, r))
            if r < low_r: low, low_r = h, r
        ok = [(h, r) for h, r in cand if r <= THR]
        if pclf is not None and ok:
            pp = pprob([(h["res"] + [vm], h) for h, _ in ok], s)
            ok = [(h, r) for (h, r), q in zip(ok, pp) if q <= ptau]
        if ok:
            best = max(ok, key=lambda x: x[1])[0]
        return best, low

    for s in range(first, last):
        for h in H:
            for r in [r for r in h["res"] if int(V[r].end_slot) <= s]:
                h["res"].remove(r); h["free_pes"] += int(V[r].pes); h["free_ram"] += int(V[r].ram_mib)
        for vm in arrivals.get(s, []):
            if placement == "first-fit":
                c = [h for h in H if fits(h, V[vm])]; choice = c[0] if c else None
            elif placement == "best-fit":
                c = [h for h in H if fits(h, V[vm])]
                choice = min(c, key=lambda h: h["cap"] - sum(V[r].pes * V[r].mips_per_pe for r in h["res"])) if c else None
            else:
                b, lo = pick_target(vm, s)
                choice = b or lo
            if choice is None:
                rejected += 1
            else:
                move(vm, None, choice)
        if log:
            occ = [h for h in H if h["res"]]
            for h in occ:
                rows.append(ctx.feats(h["res"], s, h["cap"], h["pes"]) + labs(h["res"], s, h["cap"]) + [0])
                if trace is not None:
                    trace.append((s, h["id"], list(h["res"]), 0))
            allv = [(r, h) for h in occ for r in h["res"]]
            for _ in range(cf_per_slot if len(occ) >= 2 else 0):
                r, src = allv[int(rng.integers(len(allv)))]
                if rng.random() < 0.6:     # 假設把 VM r 加到另一台主機
                    dsts = [h for h in occ if h is not src and fits(h, V[r])]
                    if dsts:
                        d = dsts[int(rng.integers(len(dsts)))]
                        m = d["res"] + [r]
                        rows.append(ctx.feats(m, s, d["cap"], d["pes"]) + labs(m, s, d["cap"]) + [1])
                        if trace is not None:
                            trace.append((s, d["id"], m, 1))
                elif len(src["res"]) >= 2:  # 假設把 VM r 從原主機移走
                    m = [x for x in src["res"] if x != r]
                    rows.append(ctx.feats(m, s, src["cap"], src["pes"]) + labs(m, s, src["cap"]) + [2])
                    if trace is not None:
                        trace.append((s, src["id"], m, 2))
        if migrate:
            if trigger == "est":
                order = sorted(H, key=lambda h: -load(h, s) / h["cap"])
                over = [h for h in order if load(h, s) / h["cap"] > THR]
            else:
                occ = [h for h in H if h["res"]]
                p = prob([(h["res"], h) for h in occ], s)
                over = [h for h, pp in sorted(zip(occ, p), key=lambda x: -x[1]) if pp > tau]
            for h in over:
                cand = [r for r in h["res"] if s - last_move.get(r, -99) >= COOLDOWN and int(V[r].start_slot) < s]
                if not cand:
                    continue
                if trigger == "est":
                    ok = [r for r in cand if load(h, s, minus=r) / h["cap"] <= THR]
                    vm = min(ok, key=lambda r: e(r, s)) if ok else max(cand, key=lambda r: e(r, s))
                else:
                    rest = [[x for x in h["res"] if x != r] for r in cand]
                    ne = [i for i, m in enumerate(rest) if m]
                    pp = np.zeros(len(cand))
                    if ne:
                        pp[ne] = prob([(rest[i], h) for i in ne], s)
                    ok = [r for r, q in zip(cand, pp) if q <= tau]
                    vm = min(ok, key=lambda r: e(r, s)) if ok else cand[int(np.argmin(pp))]
                dst, _ = pick_target(vm, s, exclude=h)
                if dst is not None:
                    if moves is not None:
                        moves.append((s, vm, h["id"], dst["id"]))
                    move(vm, h, dst); last_move[vm] = s; migrations += 1
        for h in H:
            d = sum(act[(r, s)] for r in h["res"])
            high += d > THR * h["cap"]; total += 1; used += bool(h["res"])
    res = dict(vms=len(vms), rejected=rejected, migrations=migrations, host_slots=total, high_load_slots=high,
               avg_hosts_in_use=used / max(1, last - first))
    if log:
        res["rows"] = np.array(rows, dtype=np.float32)
    return res


def folders(split, n, types=MT.TYPES):
    return [(t, os.path.join(TYPES_DIR, split, t, f"seed_{s}")) for t in types for s in MT.seeds_for(t, split, n)]


# ---------------------------------------------------------------- 指令
def check():
    bad = 0
    for t, d in folders("val", 3):
        ctx = Ctx(d)
        for kw, mk in [(dict(est="prev"), dict(est_kind="prev")), (dict(est="prev", k=1.1), dict(est_kind="prev", k=1.1)),
                       (dict(est="prev", placement="best-fit"), dict(est_kind="prev", placement="best-fit")),
                       (dict(est="prev", migrate=False), dict(est_kind="prev", migrate=False))]:
            a, b = run(ctx, **kw), M.simulate(d, **mk)
            if any(a[x] != b[x] for x in ("high_load_slots", "migrations", "rejected")):
                bad += 1; print("不一致", d, kw, a, b)
    print("check 完成：8 型別 × 3 組 × 4 種設定，不一致", bad)


POLICIES = [dict(est="prev", k=1.0), dict(est="prev", migrate=False), dict(est="prev", migrate=False, placement="best-fit")]


def _collect(arg):
    ti, d, seed = arg
    ctx = Ctx(d)
    out = []
    for j, pol in enumerate(POLICIES):
        r = run(ctx, log=True, rng=np.random.default_rng(seed * 10 + j), **pol)
        out.append(np.c_[r["rows"], np.full(len(r["rows"]), seed), np.full(len(r["rows"]), j), np.full(len(r["rows"]), ti)])
    return np.vstack(out)


def _collect_h(arg):
    ti, d, seed = arg
    ctx = Ctx(d)
    out = []
    for j, pol in enumerate(POLICIES):
        r = run(ctx, log=True, rng=np.random.default_rng(seed * 10 + j), horizons=(1, 6), **pol)
        out.append(np.c_[r["rows"], np.full(len(r["rows"]), seed), np.full(len(r["rows"]), j), np.full(len(r["rows"]), ti)])
    return np.vstack(out)


def collect_h(split, n, jobs=2):
    """和 collect 相同的情境與策略，但每筆同時記 y1（下一格）與 y6（6 格內）兩種標籤。"""
    args = [(MT.TYPES.index(t), d, int(d.rsplit("_", 1)[1])) for t, d in folders(split, n)]
    with ProcessPoolExecutor(jobs) as ex:
        arr = np.vstack(list(ex.map(_collect_h, args, chunksize=2)))
    out = os.path.join(OUT, f"host_ml_{split}_h6.npz")
    np.savez_compressed(out, data=arr, cols=np.array(FEATS + ["y1", "y6", "kind", "seed", "policy", "type"]))
    nf = len(FEATS)
    df = pd.DataFrame(dict(type=[MT.TYPES[int(i)] for i in arr[:, nf + 5]], y1=arr[:, nf], y6=arr[:, nf + 1]))
    print(f"寫出 {out}：{len(arr)} 筆")
    print(df.groupby("type", sort=False).agg(rows=("y1", "size"), y1=("y1", "sum"), y6=("y6", "sum")).to_string())


def train_place(per_type=100_000):
    """放置用的主機分類器：預測「加入後 6 格內會不會 > 85%」。模型與參數沿用選出的隨機森林。"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score
    nf = len(FEATS)
    tr = np.load(os.path.join(OUT, "host_ml_train_h6.npz"))["data"]
    va = np.load(os.path.join(OUT, "host_ml_val_h6.npz"))["data"]
    rng = np.random.default_rng(42)
    sel = np.concatenate([rng.choice(np.flatnonzero(tr[:, nf + 5] == ti), per_type, replace=False)
                          for ti in range(len(MT.TYPES))])
    m = RandomForestClassifier(n_estimators=100, min_samples_leaf=20, max_features="sqrt", n_jobs=2, random_state=42)
    m.fit(tr[sel, :nf], tr[sel, nf + 1].astype(int))
    m.n_jobs = 1
    p = m.predict_proba(va[:, :nf])[:, 1]
    yv = va[:, nf + 1].astype(int)
    print(f"y6 正例：訓練 {int(tr[sel, nf + 1].sum())} / {len(sel)}，驗證 AP {average_precision_score(yv, p):.3f}")
    for ti, t in enumerate(MT.TYPES):
        mk = va[:, nf + 5] == ti
        if yv[mk].sum():
            print(f"  {MT.TYPE_ZH[t]}：AP {average_precision_score(yv[mk], p[mk]):.3f}（正例 {int(yv[mk].sum())}）")
    joblib.dump(m, os.path.join(HERE, "models", "host_ml_place_h6.joblib"), compress=3)


def collect(split, n, jobs=2):
    args = [(MT.TYPES.index(t), d, int(d.rsplit("_", 1)[1])) for t, d in folders(split, n)]
    with ProcessPoolExecutor(jobs) as ex:
        arr = np.vstack(list(ex.map(_collect, args, chunksize=2)))
    out = os.path.join(OUT, f"host_ml_{split}.npz")
    np.savez_compressed(out, data=arr, cols=np.array(FEATS + ["y", "kind", "seed", "policy", "type"]))
    nf = len(FEATS)
    df = pd.DataFrame(dict(type=[MT.TYPES[int(i)] for i in arr[:, nf + 4]], y=arr[:, nf]))
    print(f"寫出 {out}：{len(arr)} 筆")
    print(df.groupby("type", sort=False).agg(rows=("y", "size"), positives=("y", "sum"), pos_rate=("y", "mean")).to_string())


def model_zoo():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "邏輯迴歸": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        "隨機森林": RandomForestClassifier(n_estimators=100, min_samples_leaf=20, max_features="sqrt", n_jobs=2,
                                       random_state=42),
        "梯度提升樹": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=63,
                                                min_samples_leaf=50, l2_regularization=1.0, early_stopping=True,
                                                validation_fraction=0.1, random_state=42),
        "神經網路": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-4, batch_size=512,
                                                              learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                                                              n_iter_no_change=6, random_state=42)),
    }


MODEL_KEY = {"邏輯迴歸": "logreg", "隨機森林": "rf", "梯度提升樹": "gbdt", "神經網路": "mlp"}


def train(per_type=100_000):
    import time
    from sklearn.metrics import average_precision_score, roc_auc_score
    nf = len(FEATS)
    tr = np.load(os.path.join(OUT, "host_ml_train.npz"))["data"]
    va = np.load(os.path.join(OUT, "host_ml_val.npz"))["data"]
    rng = np.random.default_rng(42)
    parts = []
    for ti in range(len(MT.TYPES)):
        rows = np.flatnonzero(tr[:, nf + 4] == ti)
        if len(rows) < per_type:
            raise SystemExit(f"{MT.TYPES[ti]} 只有 {len(rows)} 筆，不足 {per_type}")
        parts.append(rng.choice(rows, per_type, replace=False))
    sel = np.concatenate(parts)
    X, y = tr[sel, :nf], tr[sel, nf].astype(int)
    summ = pd.DataFrame(dict(type=[MT.TYPES[int(i)] for i in tr[sel, nf + 4]], y=y)).groupby("type", sort=False).agg(
        rows=("y", "size"), positives=("y", "sum"))
    summ.to_csv(os.path.join(OUT, "host_ml_train_rows.csv"))
    print("訓練資料：\n" + summ.to_string())
    Xv, yv, tv = va[:, :nf], va[:, nf].astype(int), va[:, nf + 4]
    metrics = []
    os.makedirs(os.path.join(HERE, "models", "host_ml_candidates"), exist_ok=True)
    for name, m in model_zoo().items():
        t0 = time.time()
        m.fit(X, y)
        secs = time.time() - t0
        if hasattr(m, "n_jobs"):
            m.n_jobs = 1          # 模擬時一次只預測幾筆，單執行緒比較快
        p = m.predict_proba(Xv)[:, 1]
        row = dict(model=name, train_seconds=round(secs, 1), AP_all=average_precision_score(yv, p),
                   AUC_all=roc_auc_score(yv, p))
        for ti, t in enumerate(MT.TYPES):
            mk = tv == ti
            row[f"AP_{t}"] = average_precision_score(yv[mk], p[mk]) if yv[mk].sum() > 0 else np.nan
        metrics.append(row)
        joblib.dump(m, os.path.join(HERE, "models", "host_ml_candidates", f"{MODEL_KEY[name]}.joblib"), compress=3)
        print(f"{name}：訓練 {secs:.0f} 秒，驗證 AP {row['AP_all']:.3f}，AUC {row['AUC_all']:.4f}", flush=True)
    base = dict(model="（對照）主機上一格負載 prev", train_seconds=0)
    pv = Xv[:, FEATS.index("agg_last")]
    base.update(AP_all=average_precision_score(yv, pv), AUC_all=roc_auc_score(yv, pv))
    for ti, t in enumerate(MT.TYPES):
        mk = tv == ti
        base[f"AP_{t}"] = average_precision_score(yv[mk], pv[mk]) if yv[mk].sum() > 0 else np.nan
    metrics.append(base)
    pd.DataFrame(metrics).round(4).to_csv(os.path.join(OUT, "host_ml_model_metrics.csv"), index=False)
    print(pd.DataFrame(metrics).round(3).to_string(index=False))


TAUS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)


def _select(arg):
    t, d, cands = arg
    ctx = Ctx(d)
    out = []
    r = run(ctx, est="prev")
    out.append(dict(type=t, case=d, method="prev", tau=None, high=r["high_load_slots"], slots=r["host_slots"],
                    mig=r["migrations"]))
    for key in cands:
        clf = joblib.load(os.path.join(HERE, "models", "host_ml_candidates", f"{key}.joblib"))
        for tau in TAUS:
            r = run(ctx, est="prev", trigger="clf", clf=clf, tau=tau)
            out.append(dict(type=t, case=d, method=key, tau=tau, high=r["high_load_slots"], slots=r["host_slots"],
                            mig=r["migrations"]))
    return out


def per_type_rate(df):
    g = df.groupby(["method", "tau", "type"], dropna=False).agg(high=("high", "sum"), slots=("slots", "sum"),
                                                                 mig=("mig", "sum")).reset_index()
    g["rate"] = g.high / g.slots * 100
    return g.groupby(["method", "tau"], dropna=False).agg(mean_rate=("rate", "mean"), mig=("mig", "sum")).reset_index()


def select(n_val=12, jobs=2):
    cands = list(MODEL_KEY.values())
    args = [(t, d, cands) for t, d in folders("val", n_val)]
    with ProcessPoolExecutor(jobs) as ex:
        df = pd.DataFrame([r for o in ex.map(_select, args) for r in o])
    df.to_csv(os.path.join(OUT, "host_ml_select_runs.csv"), index=False)
    s = per_type_rate(df)
    base = s[s.method == "prev"].iloc[0]
    budget = float(base.mig)
    rows = []
    for key in cands:
        c = s[s.method == key].sort_values("mig")
        x, yv = c.mig.to_numpy(float), c.mean_rate.to_numpy(float)
        at = float(np.interp(budget, x, yv)) if x.min() <= budget <= x.max() else np.nan
        cc = c.assign(dist=(c.mig - budget).abs())
        near = cc[cc.mig <= budget * 1.10].sort_values("mean_rate").head(1)
        if near.empty:
            near = cc.sort_values("dist").head(1)
        rows.append(dict(model=key, rate_at_prev_budget=at, chosen_tau=float(near.tau.iloc[0]),
                         chosen_rate=float(near.mean_rate.iloc[0]), chosen_mig=int(near.mig.iloc[0])))
    sel = pd.DataFrame(rows)
    sel.to_csv(os.path.join(OUT, "host_ml_select_summary.csv"), index=False)
    print(s.round(4).to_string(index=False))
    print(f"\nprev：各型別平均高負載率 {base.mean_rate:.4f}%，遷移 {int(budget)} 次（當作遷移預算）")
    print(sel.round(4).to_string(index=False))
    best = sel.sort_values("chosen_rate").iloc[0]
    info = dict(model=best.model, tau=best.chosen_tau, val_mean_rate=best.chosen_rate, val_mig=int(best.chosen_mig),
                prev_val_mean_rate=float(base.mean_rate), prev_val_mig=int(budget),
                rule="同一驗證情境上，遷移次數不超過 prev 的 1.1 倍時，各型別平均高負載率最低")
    import shutil
    shutil.copy(os.path.join(HERE, "models", "host_ml_candidates", f"{best.model}.joblib"),
                os.path.join(HERE, "models", "host_ml_best.joblib"))
    json.dump(info, open(os.path.join(HERE, "models", "host_ml_best.json"), "w", encoding="utf-8"), ensure_ascii=False,
              indent=1)
    print("最佳：", info)


_CLF = {}


def _best_clf():
    if "best" not in _CLF:          # 每個工作程序只載入一次
        _CLF["best"] = joblib.load(os.path.join(HERE, "models", "host_ml_best.joblib"))
    return _CLF["best"]


TEST_TAU = 0.2   # 主機 ML 的門檻（四種方法比較時用的值；select 在驗證集上選的是 0.3，見 TECHNICAL.md 第 18 節）


def _test(arg):
    """四種方法（和 sim_migration 的 CloudSim 測試相同）：ML×1 放置 × {不遷移、等超載再遷移、主機 ML}，
    以及不用 ML 的傳統作法（上一格負載放置 + 等超載再遷移）。"""
    t, d, tau = arg
    ctx = Ctx(d, need=("pkc",))
    clf = _best_clf()
    rec = lambda m, r: dict(type=t, case=os.path.basename(d), method=m, high=r["high_load_slots"], slots=r["host_slots"],
                            mig=r.get("migrations", 0), rej=r["rejected"], vms=r["vms"], hosts=r["avg_hosts_in_use"])
    ml1 = dict(est="prev", pest="pkc", kp=1.0)
    return [rec("ML×1 + 主機 ML", run(ctx, trigger="clf", clf=clf, tau=tau, **ml1)),
            rec("ML×1 + 等超載再遷移", run(ctx, **ml1)),
            rec("ML×1 不遷移", run(ctx, migrate=False, **ml1)),
            rec("傳統作法（上一格放置 + 等超載再遷移）", run(ctx, est="prev"))]


def test(split, n, jobs=2):
    args = [(t, d, TEST_TAU) for t, d in folders(split, n)]
    with ProcessPoolExecutor(jobs) as ex:
        df = pd.DataFrame([r for o in ex.map(_test, args) for r in o])
    df.to_csv(os.path.join(OUT, f"host_ml_{split}_runs.csv"), index=False)
    g = df.groupby(["type", "method"], sort=False).agg(high=("high", "sum"), slots=("slots", "sum"), mig=("mig", "sum"),
                                                        rej=("rej", "sum"), vms=("vms", "sum"),
                                                        hosts=("hosts", "mean")).reset_index()
    g["high_pct"] = g.high / g.slots * 100
    g["rej_pct"] = g.rej / g.vms * 100
    g.round(4).to_csv(os.path.join(OUT, f"host_ml_{split}_summary.csv"), index=False)
    print(g.pivot(index="type", columns="method", values="high_pct").round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["check", "collect", "collect-h", "train", "train-place", "select", "test"])
    ap.add_argument("--split")
    ap.add_argument("--n", type=int)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    if a.what == "check":
        check()
    elif a.what == "collect":
        collect(a.split, a.n, a.jobs)
    elif a.what == "collect-h":
        collect_h(a.split, a.n, a.jobs)
    elif a.what == "train-place":
        train_place()
    elif a.what == "train":
        train()
    elif a.what == "select":
        select(a.n or 12, a.jobs)
    else:
        test(a.split, a.n, a.jobs)


if __name__ == "__main__":
    main()
