#!/usr/bin/env python3
"""
「預測式遷移」實驗（Python，逐時段模擬）。用途：比較不同負載估計方法在「可以遷移」時的效果，給 D、A 討論用。
不是 CloudSim；初始放置與 sim_py.py（已和 CloudSim 逐筆驗證）相同，關掉遷移時兩者結果一致。

每個時段 s 的順序：
  1. 釋放 end_slot ≤ s 的 VM；依 vms.csv 順序放置 start_slot = s 的 VM（D 的 85% 規則，估計值見下）
  2. 遷移檢查（migrate=True 時）：主機依估計負載由高到低；估計負載 > 85% 的主機搬走一台 VM：
       - 挑「搬走後主機估計 ≤ 85% 的 VM 中估計最小者」，沒有就挑估計最大者；6 格內搬過的 VM 不再搬
       - 目標主機：PE、RAM 放得下，且加入後估計 ≤ 85%；取加入後估計最接近 85% 者（與 D 的規則一致）
       - 每台主機每格最多搬 1 台；遷移在當格生效（不模擬遷移時間與停機）
  3. 記錄每台主機實際負載；> 85% 記為高負載

估計方法 est(vm, s)：
  prev   = 實際值(s−1)         —— 等於「看到超載才反應」的傳統作法
  pred   = 給定的預測檔（ML 下一格、ML 一小時最高值、完美預測……）× k
初始放置 placement：est = D 的 85% 規則（用上面的估計）；first-fit / best-fit = 與 CloudSim 相同的原始規則
"""
import pandas as pd

import sim_py as S

THR, COOLDOWN = 0.85, 6


def simulate(folder, est_kind="prev", pred=None, k=1.0, migrate=True, placement="est"):
    hosts, vms, act = S.load_case(folder)
    V = {v.vm_id: v for v in vms.itertuples()}
    H = [dict(id=h.host_id, cap=float(h.pes * h.mips_per_pe), free_pes=int(h.pes), free_ram=int(h.ram_mib), res=[])
         for h in hosts.itertuples()]
    where, last_move = {}, {}
    rejected = migrations = 0
    high = total = used = 0
    first, last = int(vms.start_slot.min()), int(vms.end_slot.max())
    order = sorted(range(len(vms)), key=lambda i: int(vms.start_slot.iloc[i]))
    arrivals = {}
    for i in order:
        arrivals.setdefault(int(vms.start_slot.iloc[i]), []).append(vms.vm_id.iloc[i])

    def est(vm, s):
        return act[(vm, s - 1)] * k if est_kind == "prev" else pred[(vm, s)] * k

    def load(h, s, extra=None, minus=None):
        return sum(est(r, s) for r in h["res"] if r != minus) + (est(extra, s) if extra else 0)

    def fits(h, v):
        return h["free_pes"] >= v.pes and h["free_ram"] >= v.ram_mib

    def move(vm, src, dst):
        v = V[vm]
        if src:
            src["res"].remove(vm); src["free_pes"] += int(v.pes); src["free_ram"] += int(v.ram_mib)
        dst["res"].append(vm); dst["free_pes"] -= int(v.pes); dst["free_ram"] -= int(v.ram_mib)
        where[vm] = dst["id"]

    def pick_target(vm, s, exclude=None):
        best, best_r, low, low_r = None, -1, None, float("inf")
        for h in H:
            if h is exclude or not fits(h, V[vm]):
                continue
            r = load(h, s, extra=vm) / h["cap"]
            if r <= THR and r > best_r: best, best_r = h, r
            if r < low_r: low, low_r = h, r
        return best, low

    for s in range(first, last):
        for h in H:
            for r in [r for r in h["res"] if int(V[r].end_slot) <= s]:
                h["res"].remove(r); h["free_pes"] += int(V[r].pes); h["free_ram"] += int(V[r].ram_mib)
        for vm in arrivals.get(s, []):
            if placement == "first-fit":
                c = [h for h in H if fits(h, V[vm])]; choice = c[0] if c else None
            elif placement == "best-fit":
                c = [h for h in H if fits(h, V[vm])]
                choice = min(c, key=lambda h: h["cap"] - sum(V[r].pes * V[r].mips_per_pe for r in h["res"])) if c else None
            else:
                best, low = pick_target(vm, s)
                choice = best or low
            if choice is None:
                rejected += 1
            else:
                move(vm, None, choice)
        if migrate:
            for h in sorted(H, key=lambda h: -load(h, s) / h["cap"]):
                if load(h, s) / h["cap"] <= THR:
                    continue
                cand = [r for r in h["res"] if s - last_move.get(r, -99) >= COOLDOWN and int(V[r].start_slot) < s]
                if not cand:
                    continue
                ok = [r for r in cand if load(h, s, minus=r) / h["cap"] <= THR]
                vm = min(ok, key=lambda r: est(r, s)) if ok else max(cand, key=lambda r: est(r, s))
                dst, _ = pick_target(vm, s, exclude=h)
                if dst is not None:
                    move(vm, h, dst); last_move[vm] = s; migrations += 1
        for h in H:
            d = sum(act[(r, s)] for r in h["res"])
            high += d > THR * h["cap"]; total += 1; used += bool(h["res"])
    return dict(vms=len(vms), rejected=rejected, migrations=migrations, host_slots=total, high_load_slots=high,
                high_load_ratio=high / total if total else 0, avg_hosts_in_use=used / max(1, last - first))
