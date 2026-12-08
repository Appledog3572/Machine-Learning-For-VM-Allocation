"""Select on the team's val split (96 scenarios), report on test1-3 (480 scenarios), as in TECHNICAL.md 18.

Matched cost: a config is eligible only if, on validation, it migrates no more often and rejects no more VMs
(+0.05 pp) than the team's method (ML x1 placement + host classifier, tau 0.2; TECHNICAL.md 18.3 picks 0.2 on val).
Usage: python evaluate.py search | report
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import msim as M
import run as R

RES = M.RES
TEAM = "pkcx1.0 | hostRF tau=0.2"
NEW = ["lgb22", "lgb", "q90", "q97", "mlp", "dagger"]


def budget(val):
    t = val[val.method == TEAM].iloc[0]
    return float(t.mig_per_case), float(t.reject_pct) + 0.05


def eligible(val, b):
    return val[(val.mig_per_case <= b[0] + 1e-9) & (val.reject_pct <= b[1] + 1e-9)].sort_values(
        ["high_pct", "mig_per_case"])


def search():
    cases = M.test_cases("val")
    cfgs = json.load(open(os.path.join(RES, "grid_configs.json")))
    val = pd.read_csv(os.path.join(RES, "grid_validation.csv"))
    b = budget(val)
    nonml = eligible(val[~val.method.str.contains("pkc|hostRF")], b).iloc[0].method
    print(f"budget: {b[0]:.3f} migrations/scenario, reject <= {b[1]:.3f}%; best rule-only: {nonml}", flush=True)
    places = {"pkc": ("pkc", 1.0), "rule": tuple(cfgs[nonml]["place"])}

    def go(ms, tag):
        nonlocal val
        path = os.path.join(RES, f"search_{tag}.csv")
        s = pd.read_csv(path) if os.path.exists(path) else None
        if s is None or set(s.method) != {m for m, _ in ms}:     # resume finished stages
            s = R.summarize(R.run(ms, cases))
            s.to_csv(path, index=False)
        cfgs.update(dict(ms))
        val = pd.concat([val, s])
        print(f"-- {tag}: best eligible")
        print(eligible(s, b).head(6)[["method", "high_pct", "mig_per_case", "reject_pct", "gib_per_case"]].to_string(index=False), flush=True)
        return s

    # 1: new host models as migration trigger
    ms = []
    for name in NEW:
        taus = (0.78, 0.82, 0.85, 0.88) if name.startswith("q") else (0.05, 0.1, 0.15, 0.2, 0.3, 0.4)
        for pn, p in places.items():
            for tau in taus:
                ms.append((f"{pn}-place | {name} tau={tau}", dict(place=p, trig="risk", model=name, tau=tau)))
    s1 = go(ms, "models")
    # 2: rule changes around the best new triggers and the team forest
    base = [m for m in eligible(s1, b).drop_duplicates("method").method.head(3)]
    base += [m for m in eligible(val[val.method.str.contains("pkc.*hostRF")], b).method.head(1)]
    ms = []
    for name in base:
        c = cfgs[name]
        for label, extra in [("target<=0.1", dict(target_tau=0.1)), ("target<=0.3", dict(target_tau=0.3)),
                             ("target<=0.6", dict(target_tau=0.6)), ("min-RAM", dict(pick="ram")),
                             ("cooldown3", dict(cooldown=3)), ("2moves", dict(max_moves=2)),
                             ("min-RAM target<=0.3", dict(pick="ram", target_tau=0.3))]:
            ms.append((f"{name} | {label}", {**c, **extra}))
    s2 = go(ms, "rules")
    # 3: new VM-peak placement models with the best migration rules found so far
    top = eligible(pd.concat([s1, s2]), b).method.head(3)
    ms = []
    for name in top:
        for q in (50, 70, 90):
            for k in (0.95, 1.0, 1.1):
                ms.append((f"{name} || place vmq{q}x{k}", {**cfgs[name], "place": (f"vmq{q}", k)}))
    ms += [(f"vmq{q}x{k} | rule prev>0.85", dict(place=(f"vmq{q}", k), trig="est")) for q in (50, 70, 90)
           for k in (0.95, 1.0, 1.1)]
    go(ms, "placement")
    json.dump(cfgs, open(os.path.join(RES, "all_configs.json"), "w"))
    val.to_csv(os.path.join(RES, "validation_all.csv"), index=False)


def boot(diff, n=20000, seed=1):
    rng = np.random.default_rng(seed)
    s = diff[rng.integers(0, len(diff), (n, len(diff)))].sum(1)
    return np.percentile(s, [2.5, 97.5])


def report():
    cfgs = json.load(open(os.path.join(RES, "all_configs.json")))
    val = pd.read_csv(os.path.join(RES, "validation_all.csv"))
    b = budget(val)
    ml = r"pkc|vmq|hostRF|lgb|q90|q97|mlp|dagger"
    new = r"lgb|q90|q97|mlp|dagger|vmq"
    trig = val.method.map(lambda m: cfgs[m].get("trig", "est"))
    pl = val.method.map(lambda m: cfgs[m]["place"][0])
    isml_p = pl.str.match("pkc|vmq")
    fam = {
        "best rule-only": ~val.method.str.contains(ml),
        "best rule-only, no migration": ~val.method.str.contains(ml) & (trig == "off"),
        "best ML placement + rule migration (team VM model)": (pl == "pkc") & (trig == "est"),
        "best rule placement + ML migration": ~isml_p & (trig == "risk"),
        "best of team models, knobs retuned": val.method.str.contains(r"pkc.*hostRF") & ~val.method.str.contains(new + r"|\| "
                                              r"(?:target|min-RAM|cooldown|2moves)"),
        "best new (this experiment)": val.method.str.contains(new + r"|target|min-RAM|cooldown|2moves"),
    }
    chosen = {"traditional (team baseline)": "prevx1.0 | rule prev>0.85", "team final: ML placement + host RF": TEAM}
    for k, mask in fam.items():
        e = eligible(val[mask], b)
        if len(e):
            chosen[k] = e.iloc[0].method
    # unconstrained best, to show what extra cost buys
    chosen["no migration limit (lowest on validation)"] = val.sort_values("high_pct").iloc[0].method
    cases = [c for sp in ("test1", "test2", "test3") for c in M.test_cases(sp)]
    ms = [(label, cfgs[m]) for label, m in chosen.items()]
    df = R.run(ms, cases)
    df.to_csv(os.path.join(RES, "test_cases.csv"), index=False)
    s = R.summarize(df).set_index("method").loc[list(chosen)]
    s.insert(0, "config", [chosen[k] for k in s.index])
    wide = df.pivot_table(index=["split", "case", "type"], columns="method", values="high")
    for ref, col in (("team final: ML placement + host RF", "vs_team"), ("best rule-only", "vs_rule")):
        out = []
        for k in s.index:
            d = (wide[k] - wide[ref]).to_numpy()
            lo, hi = boot(d)
            out.append(f"{d.sum():+.0f} [{lo:+.0f},{hi:+.0f}] better {int((d < 0).sum())} worse {int((d > 0).sum())}")
        s[col] = out
    s.reset_index().to_csv(os.path.join(RES, "test_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(s.round(4).to_string())
    bys = R.summarize(df, by=("method", "split")).pivot(index="method", columns="split",
                                                       values=["high_pct", "mig_per_case"]).loc[list(chosen)]
    bys.to_csv(os.path.join(RES, "test_by_split.csv"))
    print(bys.round(4).to_string())
    t = R.summarize(df.assign(split="t23"), by=("method", "type"))
    bt = df.groupby(["method", "type"]).high.sum().unstack().loc[list(chosen)]
    bt.to_csv(os.path.join(RES, "test_by_type_high_slots.csv"))
    print(bt.to_string())
    # post-hoc curves on test: best overload reachable per migration budget, by family
    if M.EXP:       # 383 configs x 2400 scenarios would take ~9 h; not needed for the extension
        return
    allm = [(m, c) for m, c in cfgs.items()]
    cur = R.summarize(R.run(allm, cases))
    cur.to_csv(os.path.join(RES, "test_all_configs_posthoc.csv"), index=False)


if __name__ == "__main__":
    {"search": search, "report": report}[sys.argv[1]]()
