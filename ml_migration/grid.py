"""Fairness check: sweep rule-based (no ML) estimators and the team's ML pieces over the same knobs.

Validation = test1 without the azure/mixed seeds reserved for training new models (140 scenarios).
Report     = test2 + test3 (320 scenarios), never used to pick anything.
"""
import json
import os

import pandas as pd

import msim as M
import run as R


def split_test1():
    cases = M.test_cases("test1")
    reserved = [c for i, c in enumerate(cases) if c[1] in ("azure", "mixed") and i % 20 < 10]
    return reserved, [c for c in cases if c not in reserved]


PLACE = ([("prev", k) for k in (1.0, 1.1, 1.2, 1.3, 1.45)] + [("max3", 1.0), ("max3", 1.15)] +
         [("p75", 1.0), ("p75", 1.15)] + [("max12", k) for k in (0.85, 0.95, 1.0)] +
         [("pkc", k) for k in (0.9, 1.0, 1.1)])
MIG = ([("off", dict(trig="off"))] +
       [(f"rule prev>{lv}", dict(trig="est", mest=("prev", 1.0), level=lv)) for lv in (0.70, 0.75, 0.80, 0.85, 0.90)] +
       [(f"rule trend>{lv}", dict(trig="est", mest=("trend", 1.0), level=lv)) for lv in (0.80, 0.85, 0.90)] +
       [(f"rule max3>{lv}", dict(trig="est", mest=("max3", 1.0), level=lv)) for lv in (0.85, 0.90)] +
       [(f"hostRF tau={t}", dict(trig="risk", model="team_rf", tau=t)) for t in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5)])


def methods():
    out = []
    for kind, k in PLACE:
        for mname, m in MIG:
            out.append((f"{kind}x{k} | {mname}", dict(place=(kind, k), **m)))
    return out


if __name__ == "__main__":
    os.makedirs(os.path.join(M.HERE, "results"), exist_ok=True)
    _, val = split_test1()
    ms = methods()
    df = R.run(ms, val)
    s = R.summarize(df)
    s.to_csv(os.path.join(M.HERE, "results", "grid_validation.csv"), index=False)
    json.dump(dict(ms), open(os.path.join(M.HERE, "results", "grid_configs.json"), "w"))
    print(len(ms), "configs x", len(val), "scenarios done")
