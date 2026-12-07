"""Replay the selected methods' decisions in real CloudSim (live migration) and compare the metrics.

Writes work/verify/<n>/ (placements, moves, expected metrics) and jobs.tsv for java VerifyMain.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import msim as M
import run as R

OUT = os.path.join(M.HERE, "work", "verify")


def one(arg):
    n, label, cfg, (split, typ, folder) = arg
    case = M.Case(folder)
    placed, moves = {}, []

    def log(c, H, s, rng, fits):
        for h in H:
            for v in h["res"]:
                placed.setdefault(c.ids[v], h["id"])

    r = M.simulate(case, cfg, R.get_model(cfg["model"]) if cfg.get("model") else None, log=log, moves_out=moves)
    base = os.path.join(OUT, f"{n}_{split}_{typ}_{os.path.basename(folder)}")
    with open(base + ".place", "w", newline="\n") as f:
        f.writelines(f"{v},{h}\n" for v, h in placed.items())
    with open(base + ".moves", "w", newline="\n") as f:
        f.writelines(f"{s},{v},{a},{b}\n" for s, v, a, b in moves)
    return "\t".join(map(str, [label, folder, base + ".place", base + ".moves", r["rejected"], r["host_slots"],
                              r["high"], r["migrations"]]))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cases = [c for sp in ("test1", "test2", "test3") for c in M.test_cases(sp)]
    if len(sys.argv) > 1:       # a json file {label: cfg}
        ms = list(json.load(open(sys.argv[1])).items())
    else:
        s = pd.read_csv(os.path.join(M.HERE, "results", "test_summary.csv"))
        cfgs = json.load(open(os.path.join(M.HERE, "results", "all_configs.json")))
        ms = [(row.method, cfgs[row.config]) for row in s.itertuples()]
    args = [(n, label, cfg, c) for n, (label, cfg) in enumerate(ms) for c in cases]
    with ProcessPoolExecutor(14) as ex:
        lines = list(ex.map(one, args, chunksize=4))
    open(os.path.join(OUT, "jobs.tsv"), "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print(len(lines), "jobs written")
