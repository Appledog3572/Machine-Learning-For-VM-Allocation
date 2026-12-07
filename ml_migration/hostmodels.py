"""New host-risk models and VM-peak models.

Training data (never test2/test3):
  synthetic  6 types x 100 scenarios from the team generator, split 'train' (B stress pools of the train split)
  azure/mixed  test1 seeds 0-9 only (azure_subset is not in git, so this is all the real data available here)
Usage: python hostmodels.py scenarios | collect | train | dagger <model> | vm
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

import msim as M
from grid import split_test1

MT = M.HM.MT
WORK = os.path.join(M.HERE, "work")
MODELS = os.path.join(M.HERE, "models")
SYN = ["pressure", "periodic", "steady", "bursty", "ramp", "sudden"]
N_SYN = 100


def train_cases():
    syn = [("train", t, os.path.join(WORK, "train", t, f"seed_{s}")) for t in SYN for s in MT.seeds_for(t, "train", N_SYN)]
    return syn + split_test1()[0]


def make_scenarios():
    class Src:                      # MT.Sources without Azure
        split = "train"
        days = (0, 3)
        pools = {k: MT.b_stress_pool(k, MT.SPLITS["train"][2], MT.SPLITS["train"][3]) for k in ("ramp", "sudden")}
    for t in SYN:
        for s in MT.seeds_for(t, "train", N_SYN):
            MT.make(t, s, os.path.join(WORK, "train", t, f"seed_{s}"), Src)


def rich(case, members, s, h):
    """Team's 22 features + the 12 raw host-load lags + per-VM short-term sums."""
    c = case
    f = c.ctx.feats(members, s, h["cap"], h["pes"])
    ii = [c.ctx.idx[v] for v in members]
    a = s - 12 - c.s0
    W = c.X[ii, a:a + 12]
    cap = h["cap"]
    agg = W.sum(0) / cap
    trend = np.maximum(0, W[:, -1] - W[:, -2])
    f += list(agg)
    f += [W[:, -3:].max(1).sum() / cap, (W[:, -1] + trend).sum() / cap, trend.max() / cap,
          np.abs(np.diff(agg)).mean(), (agg > 0.85).sum(), (agg > 0.75).sum()]
    return f


class Booster:
    def __init__(self, d):
        self.d = d

    def __call__(self, case, combos, s):
        F = np.array([rich(case, m, s, h) for m, h in combos], dtype=np.float32)
        kind = self.d["kind"]
        if kind == "binary22":
            return self.d["model"].predict(F[:, :22])
        if kind == "binary":
            return self.d["model"].predict(F)
        if kind == "quantile":      # predicted quantile of this slot's host load / capacity
            return F[:, 0] + self.d["model"].predict(F)
        if kind == "mlp":
            Z = (F - self.d["mu"]) / self.d["sd"]
            for n, (w, b) in enumerate(self.d["layers"]):
                Z = Z @ w + b
                if n < len(self.d["layers"]) - 1:
                    Z = np.maximum(Z, 0)
            return 1 / (1 + np.exp(-Z[:, 0]))
        raise ValueError(kind)


def load(path):
    return Booster(joblib.load(path))


# ---------------------------------------------------------------- data collection
BEHAVIOUR = [dict(place=("prev", 1.0), trig="est"), dict(place=("prev", 1.0), trig="off"),
             dict(place=("max12", 0.95), trig="est"), dict(place=("p75", 1.0), trig="off")]


def _collect(arg):
    n, (split, typ, folder), policies = arg
    case = M.Case(folder)
    name = {c: i for i, c in enumerate(case.ids)}
    rows = []

    def label(ids, s, h):
        return sum(case.X[name[v], s - case.s0] for v in ids) / h["cap"]

    def log(c, H, s, rng, fits):
        occ = [h for h in H if h["res"]]
        combos = [([c.ids[v] for v in h["res"]], h) for h in occ]
        allv = [(v, h) for h in occ for v in h["res"]]
        for _ in range(3 if len(occ) >= 2 else 0):        # counterfactual host contents, as the team does
            v, src = allv[int(rng.integers(len(allv)))]
            if rng.random() < 0.6:
                d = [h for h in occ if h is not src and fits(h, v)]
                if d:
                    d = d[int(rng.integers(len(d)))]
                    combos.append(([c.ids[x] for x in d["res"] + [v]], d))
            elif len(src["res"]) >= 2:
                combos.append(([c.ids[x] for x in src["res"] if x != v], src))
        for m, h in combos:
            rows.append(rich(case, m, s, h) + [label(m, s, h), M.TYPES.index(typ)])

    for j, cfg in enumerate(policies):
        model = None
        if cfg.get("model"):
            import run as R
            model = R.get_model(cfg["model"])
        M.simulate(case, cfg, model, log=log, rng=np.random.default_rng(n * 10 + j))
    return np.array(rows, dtype=np.float32)


def collect(policies, out):
    args = [(n, c, policies) for n, c in enumerate(train_cases())]
    with ProcessPoolExecutor(14) as ex:
        data = np.vstack(list(ex.map(_collect, args)))
    np.save(out, data)
    t = data[:, -1].astype(int)
    pos = data[:, -2] > M.THR
    for i, name in enumerate(M.TYPES):
        print(f"  {name:9s} rows {int((t == i).sum()):7d} overload {int(pos[t == i].sum()):6d}")


def balanced(data, per_type=120_000, seed=42):
    rng = np.random.default_rng(seed)
    t = data[:, -1].astype(int)
    sel = []
    for i in range(len(M.TYPES)):
        idx = np.flatnonzero(t == i)
        if len(idx):
            sel.append(rng.choice(idx, min(per_type, len(idx)), replace=False))
    d = data[np.concatenate(sel)]
    return d[:, :-2], d[:, -2]


def fit_boost(X, ratio, kind, q=None):
    p = dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
             bagging_freq=1, lambda_l2=1.0, seed=7, verbosity=-1, num_threads=14)
    if kind == "quantile":
        p.update(objective="quantile", alpha=q)
        return dict(kind=kind, model=lgb.train(p, lgb.Dataset(X, ratio - X[:, 0]), 600))
    p.update(objective="binary")
    cols = X[:, :22] if kind == "binary22" else X
    return dict(kind=kind, model=lgb.train(p, lgb.Dataset(cols, (ratio > M.THR).astype(int)), 600))


def fit_mlp(X, ratio):
    import torch
    torch.manual_seed(7)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = torch.tensor((X - mu) / sd, dtype=torch.float32)
    y = torch.tensor(ratio > M.THR, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], 96), torch.nn.ReLU(), torch.nn.Linear(96, 64),
                              torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=25 * (len(Z) // 1024))
    for _ in range(25):
        perm = torch.randperm(len(Z))
        for b in range(len(Z) // 1024):
            i = perm[b * 1024:(b + 1) * 1024]
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net(Z[i])[:, 0], y[i]).backward()
            opt.step()
            sch.step()
    layers = [(l.weight.detach().numpy().T, l.bias.detach().numpy()) for l in net if isinstance(l, torch.nn.Linear)]
    return dict(kind="mlp", mu=mu, sd=sd, layers=layers)


def train():
    os.makedirs(MODELS, exist_ok=True)
    X, r = balanced(np.load(os.path.join(WORK, "host_rows.npy")))
    print("training rows", len(X), "overload", int((r > M.THR).sum()), flush=True)
    models = {"lgb22": fit_boost(X, r, "binary22"), "lgb": fit_boost(X, r, "binary"),
              "q90": fit_boost(X, r, "quantile", 0.90), "q97": fit_boost(X, r, "quantile", 0.97), "mlp": fit_mlp(X, r)}
    for name, d in models.items():
        joblib.dump(d, os.path.join(MODELS, name), compress=3)
        print("saved", name, flush=True)


def dagger(base, tau):
    """Add rows visited while the new model itself drives migration, then retrain."""
    extra = os.path.join(WORK, "host_rows_dagger.npy")
    collect([dict(place=("prev", 1.0), trig="risk", model=base, tau=tau),
             dict(place=("max12", 0.95), trig="risk", model=base, tau=tau)], extra)
    X, r = balanced(np.vstack([np.load(os.path.join(WORK, "host_rows.npy")), np.load(extra)]), per_type=150_000)
    joblib.dump(fit_boost(X, r, "binary"), os.path.join(MODELS, "dagger"), compress=3)
    print("saved dagger", len(X))


# ---------------------------------------------------------------- VM peak models (placement)
def _windows(folder, h=12):
    c = M.Case(folder)
    U = c.X / c.cap[:, None]
    W, y = [], []
    for i in range(c.n):
        a, b = c.start[i] - 12 - c.s0, c.end[i] - c.s0
        for j in range(a + 12, b):
            W.append(U[i, j - 12:j])
            y.append(U[i, j:min(j + h, b)].max())
    return np.array(W, dtype=np.float32), np.array(y, dtype=np.float32)


def vm_features(W):
    d = np.diff(W, axis=1)
    return np.column_stack([W, W.mean(1), W.max(1), W.min(1), W.std(1), W[:, -3:].max(1), W[:, -1] - W[:, -2],
                            W[:, -1] - W[:, -4], np.abs(d).mean(1), d.max(1)])


def vm():
    """LightGBM quantile of the VM's peak over its next 12 slots; writes estimator matrices for test1-3."""
    os.makedirs(MODELS, exist_ok=True)
    cases = train_cases()
    parts = [_windows(f) for _, _, f in cases]
    real = [p for p, c in zip(parts, cases) if c[0] != "train"]
    parts += real * 4                                     # the little real data there is, weighted up
    W, y = np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    F = vm_features(W)
    out_cases = [c for s in ("test1", "test2", "test3") for c in M.test_cases(s)]
    for q in (0.5, 0.7, 0.9):
        m = lgb.train(dict(objective="quantile", alpha=q, learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
                           seed=7, verbosity=-1, num_threads=14), lgb.Dataset(F, y - W[:, -1]), 400)
        for split, t, folder in out_cases:
            c = M.Case(folder)
            U = c.X / c.cap[:, None]
            n, T = U.shape
            win = np.stack([U[:, j - 12:j] for j in range(12, T)], 1).reshape(-1, 12)
            p = np.clip(win[:, -1] + m.predict(vm_features(win), num_threads=1), 0, 1).reshape(n, T - 12)
            E = np.full_like(U, np.nan)
            E[:, 12:] = p * c.cap[:, None]
            d = os.path.join(WORK, f"vmq{int(q * 100)}")
            os.makedirs(d, exist_ok=True)
            np.savez(os.path.join(d, f"{split}_{t}_{os.path.basename(folder)}.npz"), E=E)
        print("vm model q", q, "done", flush=True)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "scenarios":
        make_scenarios()
    elif what == "collect":
        collect(BEHAVIOUR, os.path.join(WORK, "host_rows.npy"))
    elif what == "train":
        train()
    elif what == "dagger":
        dagger(sys.argv[2], float(sys.argv[3]))
    elif what == "vm":
        vm()
