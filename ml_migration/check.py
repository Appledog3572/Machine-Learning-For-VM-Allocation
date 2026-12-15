"""msim must reproduce the team's four methods on all 480 scenarios: metrics and every single move."""
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import msim as M
import run as R

TEAM = {"mlp1": dict(place=("pkc", 1.0), trig="off"),
        "mlp1_mig": dict(place=("pkc", 1.0), trig="est"),
        "mlp1_clf": dict(place=("pkc", 1.0), trig="risk", tau=0.2, model="team_rf"),
        "lp_mig": dict(place=("prev", 1.0), trig="est")}
TD = os.path.join(M.REPO, "sim_migration", "testdata")


def one(arg):
    split, typ, folder = arg
    case, out = M.Case(folder), []
    for name, cfg in TEAM.items():
        mv = []
        r = M.simulate(case, cfg, R.get_model(cfg["model"]) if "model" in cfg else None, moves_out=mv)
        out.append((f"{split}/{typ}/{os.path.basename(folder)}/{name}", r, mv))
    return out


if __name__ == "__main__":
    ref = pd.read_csv(os.path.join(TD, "python_reference.csv")).set_index("job")
    mv = pd.read_csv(os.path.join(TD, "python_moves.csv"))
    moves = {j: [tuple(x) for x in g[["decided_slot" if "decided_slot" in g else g.columns[1], "vm_id", g.columns[3],
                                      g.columns[4]]].itertuples(index=False)] for j, g in mv.groupby("job")}
    cases = [c for s in ("test1", "test2", "test3") for c in M.test_cases(s)]
    same_m = same_mv = n = 0
    with ProcessPoolExecutor(14) as ex:
        for out in ex.map(one, cases):
            for job, r, got in out:
                x = ref.loc[job]
                n += 1
                same_m += (r["vms"], r["rejected"], r["host_slots"], r["high"], r["migrations"]) == tuple(
                    int(x[k]) for k in ("vms", "rejected", "host_slots", "high_load_slots", "migrations")) \
                    and abs(r["hosts"] - x.avg_hosts_in_use) < 1e-12
                same_mv += got == moves.get(job, [])
    print(f"metrics identical {same_m}/{n}, moves identical {same_mv}/{n}")
