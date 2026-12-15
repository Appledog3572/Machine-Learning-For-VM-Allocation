"""Parallel runner: every (method config) x (scenario). Risk models are referred to by name in the config:
'team_rf' (ml_prediction/models/host_ml_best.joblib) or a file under ml_migration/models/."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
import joblib
import numpy as np
import pandas as pd

import msim as M

_CASES, _MODELS = {}, {}


def get_model(name):
    if name not in _MODELS:
        if name == "team_rf":
            clf = joblib.load(os.path.join(M.MLP, "models", "host_ml_best.joblib"))
            if not hasattr(clf, "estimators_"):    # host_ml.py select may pick another model family (extension runs)
                _MODELS[name] = SkModel(clf)
                return _MODELS[name]
            clf.n_jobs = 1
            trees = [(t.tree_.feature, t.tree_.threshold, t.tree_.children_left, t.tree_.children_right,
                      t.tree_.value[:, 0, 1] / t.tree_.value[:, 0, :].sum(1)) for t in clf.estimators_]
            _MODELS[name] = FastForest(trees)
        else:
            import hostmodels
            _MODELS[name] = hostmodels.load(os.path.join(M.MODELS, name))
    return _MODELS[name]


class SkModel:
    """Any scikit-learn classifier on the team's 22 host features."""

    def __init__(self, clf):
        self.clf = clf

    def __call__(self, case, combos, s):
        F = np.asarray([case.ctx.feats(m, s, h["cap"], h["pes"]) for m, h in combos], dtype=float)
        return self.clf.predict_proba(F)[:, 1]


class FastForest:
    """The team random forest evaluated with numpy (sklearn's per-call overhead dominates tiny batches)."""

    def __init__(self, trees):
        offs = np.cumsum([0] + [len(t[0]) for t in trees])
        self.roots = offs[:-1]
        self.f = np.concatenate([t[0] for t in trees])
        self.th = np.concatenate([t[1] for t in trees])
        self.l = np.concatenate([np.where(t[2] < 0, -1, t[2] + o) for t, o in zip(trees, offs)])
        self.r = np.concatenate([np.where(t[3] < 0, -1, t[3] + o) for t, o in zip(trees, offs)])
        self.p = np.concatenate([t[4] for t in trees])

    def proba(self, F):
        F = np.asarray(F, dtype=np.float32)
        node = np.tile(self.roots, (len(F), 1))
        rows = np.arange(len(F))[:, None]
        while True:
            live = self.l[node] >= 0
            if not live.any():
                break
            go_left = F[rows, np.maximum(self.f[node], 0)] <= self.th[node]
            node = np.where(live, np.where(go_left, self.l[node], self.r[node]), node)
        acc = np.zeros(len(F))
        for k in range(node.shape[1]):          # same summation order as sklearn
            acc += self.p[node[:, k]]
        return acc / node.shape[1]

    def __call__(self, case, combos, s):
        return self.proba([case.ctx.feats(m, s, h["cap"], h["pes"]) for m, h in combos])


def _one(arg):
    (split, typ, folder), methods = arg
    case = M.Case(folder)
    out = []
    for name, cfg in methods:
        model = get_model(cfg["model"]) if cfg.get("model") else None
        r = M.simulate(case, cfg, model)
        out.append(dict(split=split, type=typ, case=os.path.basename(folder), method=name, **r))
    return out


def run(methods, cases, jobs=None):
    """methods: list of (name, cfg)."""
    with ProcessPoolExecutor(jobs or M.JOBS) as ex:
        res = [r for o in ex.map(_one, [(c, methods) for c in cases]) for r in o]
    return pd.DataFrame(res)


def summarize(df, by=("method",)):
    """High-load % = per split and data type (sum high / sum host-slots), then averaged, as the team reports it."""
    keys = list(by)
    g = df.groupby(keys + [k for k in ("split", "type") if k not in keys])[["high", "high_ov10", "high_ov25", "host_slots", "migrations", "gib",
                                              "rejected", "vms"]].sum()
    for col in ("high", "high_ov10", "high_ov25"):
        g[col + "_pct"] = 100 * g[col] / g.host_slots
    n = df.groupby(keys).size()
    a = g.groupby(keys)[["high_pct", "high_ov10_pct", "high_ov25_pct"]].mean()
    t = df.groupby(keys)[["migrations", "gib", "rejected", "vms", "high"]].sum()
    for col in ("slatah", "pdm", "slav"):
        if col in df:
            a[col] = df.groupby(keys)[col].mean()
    for col in ("energy_kwh", "cons_moves", "boots"):
        if col in df:
            a[col.replace("_kwh", "") + "_per_case"] = df.groupby(keys)[col].mean()
    a["mig_per_case"] = t.migrations / n
    a["gib_per_case"] = t.gib / n
    a["reject_pct"] = 100 * t.rejected / t.vms
    a["hosts"] = df.groupby(keys).hosts.mean()
    a["high_slots"] = t.high
    return a.reset_index()
