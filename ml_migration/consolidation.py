"""Underload consolidation (empty a lightly loaded host, then switch it off) applied to every strategy.

Same rule for all strategies: each slot, after the overload step, take the active host with the lowest estimated
load (previous-slot load); if it is below the line `cons`, try to move all its VMs to other active hosts using the
strategy's own placement rule; a move may not make the target fire the strategy's own overload rule; if any VM
cannot be moved the host is left as it is. Empty hosts are off (0 W). Test1-3, 480 scenarios.
"""
import json
import os

import pandas as pd

import msim as M
import run as R

RES = os.path.join(M.HERE, "results")
LINES = (None, 0.2, 0.3, 0.4, 0.5)


def chosen(cfgs):
    """The team's methods plus the configs evaluate.py report picked on val (results/test_summary.csv)."""
    import pandas as pd
    t = pd.read_csv(os.path.join(RES, "test_summary.csv")).set_index("method").config
    return [("traditional load-prev + migration", cfgs["prevx1.0 | rule prev>0.85"]),
            ("C final: ML placement + host RF", cfgs["pkcx1.0 | hostRF tau=0.2"]),
            ("best rule-only (val)", cfgs[t["best rule-only"]]),
            ("best new ML (val)", cfgs[t["best new (this experiment)"]])]


def strategies():
    cfgs = json.load(open(os.path.join(RES, "all_configs.json")))
    out = []
    for k in ("first", "best", "worst"):
        out.append((f"{k}-fit", dict(place=(f"nom-{k}", 1.0), trig="off")))
        out.append((f"{k}-fit + migration", dict(place=(f"nom-{k}", 1.0), trig="est", mest=("prev", 1.0))))
    out += chosen(cfgs)
    return out


def main():
    ms = [(f"{name} | cons {'off' if c is None else c}", {**cfg, "cons": c}) for name, cfg in strategies() for c in LINES]
    json.dump(dict(ms), open(os.path.join(RES, "consolidation_configs.json"), "w"))
    cases = [c for sp in ("test1", "test2", "test3") for c in M.test_cases(sp)]
    df = R.run(ms, cases)
    df.to_csv(os.path.join(RES, "consolidation_cases.csv"), index=False)
    s = R.summarize(df)
    s.insert(0, "strategy", s.method.str.split(" | cons ", regex=False).str[0])
    s.insert(1, "cons", s.method.str.split(" | cons ", regex=False).str[1])
    s = s.drop(columns="method").set_index(["strategy", "cons"]).loc[[n for n, _ in strategies()]]
    s.reset_index().to_csv(os.path.join(RES, "consolidation_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(s[["high_pct", "energy_per_case", "hosts", "mig_per_case", "cons_moves_per_case", "reject_pct",
             "high_ov25_pct"]].round(4).to_string())


if __name__ == "__main__":
    main()
