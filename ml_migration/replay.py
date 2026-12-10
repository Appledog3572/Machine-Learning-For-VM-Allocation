"""Write dashboard replays (replay.json, version 1 + migrations) of C final and the best new method.

One scenario per workload type: the test1-3 scenario where the two methods differ most in high-load host-slots.
Usage: MSIM_EXP=big py -3.13 replay.py      -> <results>/replay/*.json and index.json
Open: dashboard/index.html?load=<path to index.json>   (served from the repository root)
"""
import json
import os

import numpy as np
import pandas as pd

import msim as M
import run as R

METHODS = [("team final: ML placement + host RF", "C 最終法"), ("best new (this experiment)", "新方法")]
OUT = os.path.join(M.RES, "replay")


def pick_cases():
    df = pd.read_csv(os.path.join(M.RES, "test_cases.csv"))
    w = df[df.method.isin([m for m, _ in METHODS])].pivot_table(index=["split", "type", "case"], columns="method",
                                                                values=["high", "migrations"])
    gap = w["high"][METHODS[0][0]] - w["high"][METHODS[1][0]]
    out = []
    for t in M.TYPES:
        g = gap.xs(t, level="type")
        k = g.idxmax() if g.max() > 0 else w["migrations"].xs(t, level="type").sum(1).idxmax()
        out.append((k[0], t, k[1]))
    return out


def replay(case, cfg, policy, data):
    model = R.get_model(cfg["model"]) if cfg.get("model") else None
    moves, places = [], []
    r = M.simulate(case, cfg, model, moves_out=moves, place_out=places)
    c, x = case, case.ctx
    first, last = int(c.start.min()), int(c.end.max())
    hosts = [dict(id=h.host_id, pes=int(h.pes), mipsPerPe=float(h.mips_per_pe), ramMib=int(h.ram_mib),
                  capacityMips=float(h.pes * h.mips_per_pe)) for h in x.hosts.itertuples()]
    idx = {v: i for i, v in enumerate(c.ids)}
    where = {vm: h for _, vm, h, _, _ in places}
    vms = []
    for i, vm in enumerate(c.ids):
        hf = max(c.s0, int(c.start[i]) - 12)
        a = c.X[i, hf - c.s0:int(c.end[i]) - c.s0]
        vms.append(dict(id=vm, startSlot=int(c.start[i]), endSlot=int(c.end[i]), pes=int(c.pes[i]),
                        mipsPerPe=float(c.cap[i] / c.pes[i]), ramMib=int(c.ram[i]), capacityMips=float(c.cap[i]),
                        hostId=where.get(vm), historyFirstSlot=hf, actualMips=[round(float(y), 3) for y in a]))
    placements = [dict(vmId=vm, slot=s, simTimeS=s * 300.0, hostId=h, estimatedMips=est,
                       candidates=[dict(hostId=hid, reservedMips=res, estimatedLoadMips=el) for hid, res, el in cands])
                  for s, vm, h, est, cands in places]
    migrations = [dict(slot=s, vmId=vm, fromHost=a, toHost=b) for s, vm, a, b in moves]
    events = []
    for s, vm, h, _, _ in places:
        events.append((s * 300.0, "建立" if h else "拒絕", vm, h))
    for s, vm, a, b in moves:
        events.append((s * 300.0 + 1, f"遷移 {a} →", vm, b))
    for i, vm in enumerate(c.ids):
        if where.get(vm):
            events.append((c.end[i] * 300.0, "結束", vm, None))
    events = [dict(timeS=float(t), event=e, vmId=vm, hostId=h) for t, e, vm, h in sorted(events, key=lambda e: e[0])]
    # per-slot demand on the hosts after this slot's migrations, as msim scores it
    at = dict(where)
    by_slot = {}
    for s, vm, a, b in moves:
        by_slot.setdefault(s, []).append((vm, b))
    hs = {h["id"]: dict(demandMips=[], vmCount=[]) for h in hosts}
    high = used = 0
    for s in range(first, last):
        for vm, b in by_slot.get(s, []):
            at[vm] = b
        d = {h["id"]: 0.0 for h in hosts}
        n = {h["id"]: 0 for h in hosts}
        for vm, h in at.items():
            i = idx[vm]
            if h and c.start[i] <= s < c.end[i]:
                d[h] += float(c.X[i, s - c.s0]); n[h] += 1
        for h in hosts:
            hs[h["id"]]["demandMips"].append(round(d[h["id"]], 3)); hs[h["id"]]["vmCount"].append(n[h["id"]])
            high += d[h["id"]] > M.THR * h["capacityMips"]; used += n[h["id"]] > 0
    assert high == r["high"], (data, policy, high, r["high"])      # replay matches the simulator's score
    total = len(hosts) * (last - first)
    summary = dict(vms=c.n, rejected=r["rejected"], failureRate=r["rejected"] / c.n, highLoadSlots=high, hostSlots=total,
                   highLoadRatio=high / total, avgHostsInUse=used / (last - first), migrations=r["migrations"])
    return dict(version=1, policy=policy, data=data, slotSeconds=300, threshold=M.THR, firstSlot=first, lastSlot=last,
                hosts=hosts, vms=vms, placements=placements, events=events, hostSlots=hs, migrations=migrations,
                summary=summary)


def main():
    cfgs = json.load(open(os.path.join(M.RES, "all_configs.json")))
    summ = pd.read_csv(os.path.join(M.RES, "test_summary.csv")).set_index("method")
    os.makedirs(OUT, exist_ok=True)
    files = []
    for split, typ, name in pick_cases():
        case = M.Case(os.path.join(M.SCEN, split, typ, name))
        for method, label in METHODS:
            d = replay(case, cfgs[summ.loc[method, "config"]], label, f"{split}/{typ}/{name}")
            f = f"{split}_{typ}_{name}__{'C_final' if method.startswith('team') else 'new'}.json"
            json.dump(d, open(os.path.join(OUT, f), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
            files.append(f)
            s = d["summary"]
            print(f"{split}/{typ}/{name:12s} {label:6s} high {s['highLoadSlots']:3d}  migrations {s['migrations']:2d}  "
                  f"rejected {s['rejected']}", flush=True)
    json.dump(files, open(os.path.join(OUT, "index.json"), "w"), indent=0)


if __name__ == "__main__":
    main()
