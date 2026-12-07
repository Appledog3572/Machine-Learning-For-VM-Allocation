"""Slot-by-slot placement + migration simulator with pluggable estimators and host-risk models.

Same step order and tie-breaking as ml_prediction/host_ml.py run() and sim_migration (check.py verifies the
four team methods move by move against sim_migration/testdata). Extras on top of the team rule, all off by default:
arbitrary estimator matrices, a different 85% trigger level, a risk model on the migration target, "move the
smallest-RAM VM", and migration-cost accounting (GiB moved, high-load slots if a move costs CPU on both hosts).
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "ml_prediction"))
import host_ml as HM  # noqa: E402  (team code: features, scenario types)

warnings.filterwarnings("ignore")
THR = 0.85
SCEN = os.path.join(REPO, "sim_migration", "testdata", "scenarios")
TYPES = HM.MT.TYPES
OVERHEADS = (0.1, 0.25)
P_IDLE, P_MAX, SLOT_H = 93.7, 135.0, 5 / 60


def test_cases(split, lo=0, hi=20):
    out = []
    for t in TYPES:
        for s in HM.MT.seeds_for(t, split, 20)[lo:hi]:
            out.append((split, t, os.path.join(SCEN, split, t, f"seed_{s}")))
    return out


class Case:
    def __init__(self, folder):
        self.ctx = c = HM.Ctx(folder)
        v = c.vms
        self.n = len(v)
        self.ids = list(v.vm_id)
        self.start = v.start_slot.to_numpy().astype(int)
        self.end = v.end_slot.to_numpy().astype(int)
        self.pes = v.pes.to_numpy().astype(int)
        self.ram = v.ram_mib.to_numpy().astype(int)
        self.cap = (v.pes * v.mips_per_pe).to_numpy().astype(float)
        self.X = c.X            # [vm, slot - s0] actual MIPS
        self.s0 = c.s0
        self.folder = folder
        self._est = {}

    def est(self, kind):
        """Estimator matrix E[vm, slot - s0] (MIPS). Every value uses only slots < slot."""
        if kind in self._est:
            return self._est[kind]
        X = self.X
        E = np.full_like(X, np.nan)
        if kind == "pkc":      # team ML: one-hour VM peak prediction
            p = pd.read_csv(os.path.join(self.folder, "pred_pkc100.csv"))
            idx = {v: i for i, v in enumerate(self.ids)}
            E[p.vm_id.map(idx).to_numpy(), p.target_time_slot.to_numpy() - self.s0] = p.predicted_cpu_mips.to_numpy()
        elif kind.startswith("vmq"):       # new VM-peak models (hostmodels.py vm)
            split, typ, name = os.path.normpath(self.folder).split(os.sep)[-3:]
            E = np.load(os.path.join(HERE, "work", kind, f"{split}_{typ}_{name}.npz"))["E"]
        else:
            for j in range(12, X.shape[1]):
                w = X[:, j - 12:j]
                if kind == "prev":
                    E[:, j] = w[:, -1]
                elif kind == "max3":
                    E[:, j] = w[:, -3:].max(1)
                elif kind == "max12":
                    E[:, j] = w.max(1)
                elif kind == "p75":
                    E[:, j] = np.percentile(w, 75, axis=1)
                elif kind == "trend":
                    E[:, j] = np.clip(w[:, -1] + np.maximum(0, w[:, -1] - w[:, -2]), 0, self.cap)
                else:
                    raise ValueError(kind)
        self._est[kind] = E
        return E


def simulate(case, cfg, model=None, log=None, rng=None, moves_out=None):
    """cfg keys: place (estimator, k), trig ('est' | 'risk' | 'off'), mest (estimator, k), level (trigger line),
    tau, target_tau (risk model must also accept the migration target), pick ('est' | 'ram'), cooldown, max_moves,
    cons (underload line for consolidation, None = off), cons_hosts (hosts emptied per slot, default 1).
    model: callable(list of (members, host_index), slot) -> risk in [0,1]."""
    c, x = case, case.ctx
    pk, pkk = cfg.get("place", ("pkc", 1.0))
    nominal = pk.startswith("nom-")      # first-fit / best-fit / worst-fit on nominal free CPU
    EP = None if nominal else c.est(pk) * pkk
    mk, mkk = cfg.get("mest", ("prev", 1.0))
    EM = c.est(mk) * mkk
    trig, level = cfg.get("trig", "est"), cfg.get("level", THR)
    tau, ttau = cfg.get("tau", 0.2), cfg.get("target_tau")
    pick, cooldown, max_moves = cfg.get("pick", "est"), cfg.get("cooldown", 6), cfg.get("max_moves", 1)
    cons, cons_hosts = cfg.get("cons"), cfg.get("cons_hosts", 1)
    H = [dict(id=h.host_id, i=i, cap=float(h.pes * h.mips_per_pe), pes=int(h.pes), free_pes=int(h.pes),
              free_ram=int(h.ram_mib), res=[]) for i, h in enumerate(x.hosts.itertuples())]
    first, last = int(c.start.min()), int(c.end.max())
    arrivals = {}
    for i in sorted(range(c.n), key=lambda i: c.start[i]):
        arrivals.setdefault(int(c.start[i]), []).append(i)
    last_move = {}
    rejected = migrations = high = total = used = cons_moves = cons_hosts_off = boots = 0
    energy = 0.0
    was_on = [False] * len(H)
    gib = 0.0
    high_ov = [0] * len(OVERHEADS)
    act = c.X

    def load(E, h, j, extra=None, minus=None):
        a = 0.0
        for r in h["res"]:
            if r != minus:
                a += E[r, j]
        return a + (E[extra, j] if extra is not None else 0)

    def fits(h, v):
        return h["free_pes"] >= c.pes[v] and h["free_ram"] >= c.ram[v]

    def add(h, v):
        h["res"].append(v); h["free_pes"] -= c.pes[v]; h["free_ram"] -= c.ram[v]

    def remove(h, v):
        h["res"].remove(v); h["free_pes"] += c.pes[v]; h["free_ram"] += c.ram[v]

    def risk(combos, s):
        return model(c, [([c.ids[v] for v in m], h) for m, h in combos], s)

    def pick_target(v, s, exclude=None, guard=False, only=None):
        j = s - c.s0
        if nominal:
            best = None
            for h in H:
                if h is exclude or not fits(h, v) or (only is not None and not only(h)):
                    continue
                f = h["free_pes"]
                if (best is None or (pk == "nom-best" and f < best["free_pes"])
                        or (pk == "nom-worst" and f > best["free_pes"])):
                    best = h
                if pk == "nom-first":
                    break
            return best, best
        cand, low, low_r = [], None, float("inf")
        for h in H:
            if h is exclude or not fits(h, v) or (only is not None and not only(h)):
                continue
            r = load(EP, h, j, extra=v) / h["cap"]
            cand.append((h, r))
            if r < low_r:
                low, low_r = h, r
        ok = [(h, r) for h, r in cand if r <= THR]
        if guard and ok:
            q = risk([(h["res"] + [v], h) for h, _ in ok], s)
            ok = [(h, r) for (h, r), p in zip(ok, q) if p <= ttau]
        best, best_r = None, -1.0
        for h, r in ok:
            if r > best_r:
                best, best_r = h, r
        return best, low

    for s in range(first, last):
        j = s - c.s0
        for h in H:
            for r in [r for r in h["res"] if c.end[r] <= s]:
                remove(h, r)
        for v in arrivals.get(s, []):
            best, low = pick_target(v, s)
            choice = best or low
            if choice is None:
                rejected += 1
            else:
                add(choice, v)
        if log is not None:
            log(c, H, s, rng, fits)
        moved = []
        if trig != "off":
            for _ in range(max_moves):
                if trig == "est":
                    order = sorted(H, key=lambda h: -load(EM, h, j) / h["cap"])
                    over = [h for h in order if load(EM, h, j) / h["cap"] > level]
                else:
                    occ = [h for h in H if h["res"]]
                    p = risk([(h["res"], h) for h in occ], s) if occ else []
                    over = [h for h, q in sorted(zip(occ, p), key=lambda t: -t[1]) if q > tau]
                for h in over:
                    cand = [r for r in h["res"] if s - last_move.get(r, -99) >= cooldown and c.start[r] < s]
                    if not cand:
                        continue
                    if trig == "est":
                        ok = [r for r in cand if load(EM, h, j, minus=r) / h["cap"] <= level]
                        fallback = lambda: max(cand, key=lambda r: EM[r, j])
                    else:
                        rest = [[y for y in h["res"] if y != r] for r in cand]
                        ne = [i for i, m in enumerate(rest) if m]
                        pp = np.zeros(len(cand))
                        if ne:
                            pp[ne] = risk([(rest[i], h) for i in ne], s)
                        ok = [r for r, q in zip(cand, pp) if q <= tau]
                        fallback = lambda: cand[int(np.argmin(pp))]
                    if ok:
                        v = min(ok, key=(lambda r: (c.ram[r], EM[r, j])) if pick == "ram" else (lambda r: EM[r, j]))
                    else:
                        v = fallback()
                    dst, _ = pick_target(v, s, exclude=h, guard=ttau is not None)
                    if dst is not None:
                        remove(h, v); add(dst, v); last_move[v] = s
                        moved.append((v, h["i"], dst["i"]))
                        migrations += 1
                        gib += c.ram[v] / 1024
                        if moves_out is not None:
                            moves_out.append((s, c.ids[v], h["id"], dst["id"]))
        if cons is not None:
            touched = {a for _, a, _ in moved} | {b for _, _, b in moved}

            def triggers(h):
                """Would this host fire the strategy's own overload rule? (no-migration strategies: prev > 85%)"""
                if trig == "risk":
                    return risk([(h["res"], h)], s)[0] > tau
                return load(EM, h, j) / h["cap"] > (level if trig == "est" else THR)

            occ = sorted((h for h in H if h["res"] and h["i"] not in touched), key=lambda h: load(EM, h, j))
            done = 0
            for src in occ:
                if done >= cons_hosts or load(EM, src, j) / src["cap"] >= cons:
                    break
                vs = list(src["res"])
                if any(s - last_move.get(r, -99) < cooldown or c.start[r] >= s for r in vs):
                    continue
                plan = []
                for v in sorted(vs, key=lambda r: -EM[r, j]):
                    dst, _ = pick_target(v, s, exclude=src, guard=ttau is not None,
                                         only=lambda h: bool(h["res"]) and h is not src)
                    if dst is None:
                        break
                    remove(src, v); add(dst, v); plan.append((v, dst))
                    if triggers(dst):
                        break
                else:
                    for v, dst in plan:
                        last_move[v] = s
                        moved.append((v, src["i"], dst["i"]))
                        migrations += 1; cons_moves += 1
                        gib += c.ram[v] / 1024
                        if moves_out is not None:
                            moves_out.append((s, c.ids[v], src["id"], dst["id"]))
                    cons_hosts_off += 1; done += 1
                    continue
                for v, dst in reversed(plan):      # could not empty the host: undo
                    remove(dst, v); add(src, v)
        extra = np.zeros(len(H))
        for v, a, b in moved:
            extra[a] += act[v, j]; extra[b] += act[v, j]
        for h in H:
            d = 0.0
            for r in h["res"]:
                d += act[r, j]
            high += d > THR * h["cap"]
            for n, alpha in enumerate(OVERHEADS):
                high_ov[n] += d + alpha * extra[h["i"]] > THR * h["cap"]
            total += 1
            on = bool(h["res"])
            used += on
            boots += on and not was_on[h["i"]]
            was_on[h["i"]] = on
            if on:      # linear SPECpower model (HP ProLiant ML110 G5: 93.7 W idle, 135 W full), 5-minute slot
                energy += (P_IDLE + (P_MAX - P_IDLE) * min(1.0, d / h["cap"])) * SLOT_H / 1000
    return dict(vms=c.n, rejected=rejected, migrations=migrations, host_slots=total, high=int(high),
                high_ov10=int(high_ov[0]), high_ov25=int(high_ov[1]), gib=gib,
                hosts=used / max(1, last - first), energy_kwh=energy, cons_moves=cons_moves,
                cons_hosts_off=cons_hosts_off, boots=boots)
