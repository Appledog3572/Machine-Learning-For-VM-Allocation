"""Oracle reference: the same simulator and rules, but placement and migration read the ACTUAL future load.

Not a realizable method and not a proof of a lower bound; it shows what the rules can reach with perfect
prediction, i.e. how much room is left for better estimators.
  place 'fut12'  actual peak of the next hour (what the team's VM model predicts)
  place 'now'    actual load of the slot being placed (perfect one-step knowledge)
  mig   'now'    move when this slot's actual host load > 85% (before it is scored)
  relaxed        same, but up to 4 moves per host per slot and no cooldown
Writes results/oracle_cases.csv, oracle_summary.csv, oracle_by_split.csv.
"""
import os

import pandas as pd

import msim as M
import run as R

RES = os.path.join(M.HERE, "results")
MIG = {"trig": "est", "mest": ["now", 1.0], "level": 0.85}
CFGS = {}
for p in ("fut12", "now"):
    CFGS[f"oracle {p} placement, no migration"] = {"place": [p, 1.0], "trig": "off"}
    CFGS[f"oracle {p} placement + oracle migration"] = {"place": [p, 1.0], **MIG}
    CFGS[f"oracle {p} placement + oracle migration, relaxed"] = {"place": [p, 1.0], **MIG, "max_moves": 4, "cooldown": 0}


def main():
    cases = [c for sp in ("test1", "test2", "test3") for c in M.test_cases(sp)]
    df = R.run(list(CFGS.items()), cases)
    df.to_csv(os.path.join(RES, "oracle_cases.csv"), index=False)
    s = R.summarize(df).set_index("method").loc[list(CFGS)]
    s.insert(0, "config", [str(CFGS[k]) for k in s.index])
    s.reset_index().to_csv(os.path.join(RES, "oracle_summary.csv"), index=False)
    bys = R.summarize(df, by=("method", "split")).pivot(index="method", columns="split",
                                                       values=["high_pct", "mig_per_case"]).loc[list(CFGS)]
    bys.to_csv(os.path.join(RES, "oracle_by_split.csv"))
    pd.set_option("display.width", 250)
    print(s.drop(columns="config")[["high_pct", "mig_per_case", "reject_pct", "hosts", "energy_per_case"]].round(4).to_string())
    print(bys.round(4).to_string())


if __name__ == "__main__":
    main()
