#!/usr/bin/env python3
"""
A 的 CloudSim Plus 模擬器（sim/src/main/java/vmalloc）放置規則的 Python 複本，只用來「設計測資時快速試跑」。
正式結果一律以 run_compare.ps1（CloudSim）為準；本檔先以既有模擬結果逐筆驗證一致才使用。

複製的規則：
  - VM 依 start_slot 到達（同時到達依 vms.csv 順序）；end_slot 時釋放
  - 可行主機：剩餘 PE ≥ VM 的 PE、剩餘 RAM ≥ VM 的 RAM
  - first-fit：第一台可行主機；best-fit：放置後名目剩餘 MIPS 最少者
  - load-prev / load-ml：估計負載 = 新 VM 估計 + 主機上每台 VM 在同一時段的估計；
    取估計比例 ≤ 85% 中最接近 85% 者，全部超過則取最低者
  - 高負載比例 = 實際需求 > 85% 的（主機, 時段）÷ 全部（主機, 時段），時段範圍 [最早 start, 最晚 end)
"""
import pandas as pd

THR = 0.85


def load_case(folder):
    hosts = pd.read_csv(f"{folder}/hosts.csv")
    vms = pd.read_csv(f"{folder}/vms.csv")
    wl = pd.read_csv(f"{folder}/workload.csv")
    act = {(r.vm_id, int(r.time_slot)): float(r.actual_cpu_mips) for r in wl.itertuples()}
    return hosts, vms, act


def simulate(folder, policy, pred=None):
    """policy: first-fit | best-fit | load-prev | load-ml（需要 pred: dict[(vm, slot)] → MIPS）。"""
    hosts, vms, act = load_case(folder)
    H = [dict(id=h.host_id, pes=int(h.pes), cap=float(h.pes * h.mips_per_pe), ram=int(h.ram_mib),
              free_pes=int(h.pes), free_ram=int(h.ram_mib), res=[]) for h in hosts.itertuples()]
    order = sorted(range(len(vms)), key=lambda i: int(vms.start_slot.iloc[i]))   # stable
    V = {v.vm_id: v for v in vms.itertuples()}
    host_of, rejected = {}, 0

    def est(vm, t):
        return act[(vm, t - 1)] if policy == "load-prev" else pred[(vm, t)]

    for i in order:
        v = vms.iloc[i]
        t = int(v.start_slot)
        for h in H:                                  # 釋放已結束的 VM
            for r in [r for r in h["res"] if int(V[r].end_slot) <= t]:
                h["res"].remove(r); h["free_pes"] += int(V[r].pes); h["free_ram"] += int(V[r].ram_mib)
        cand = [h for h in H if h["free_pes"] >= v.pes and h["free_ram"] >= v.ram_mib]
        choice = None
        if cand:
            if policy == "first-fit":
                choice = cand[0]
            elif policy == "best-fit":
                choice = min(cand, key=lambda h: h["cap"] - sum(V[r].pes * V[r].mips_per_pe for r in h["res"]))
            else:
                mine = est(v.vm_id, t)
                best_u, best_ur, low, low_r = None, -1, None, float("inf")
                for h in cand:
                    ratio = (mine + sum(est(r, t) for r in h["res"])) / h["cap"]
                    if ratio <= THR and ratio > best_ur: best_u, best_ur = h, ratio
                    if ratio < low_r: low, low_r = h, ratio
                choice = best_u or low
        if choice is None:
            rejected += 1
            continue
        choice["res"].append(v.vm_id); choice["free_pes"] -= int(v.pes); choice["free_ram"] -= int(v.ram_mib)
        host_of[v.vm_id] = choice["id"]

    first, last = int(vms.start_slot.min()), int(vms.end_slot.max())
    high = total = 0
    used = 0
    for s in range(first, last):
        for h in H:
            members = [vm for vm, hid in host_of.items() if hid == h["id"]
                       and int(V[vm].start_slot) <= s < int(V[vm].end_slot)]
            d = sum(act[(vm, s)] for vm in members)
            high += d > THR * h["cap"]; total += 1; used += bool(members)
    return dict(policy=policy, vms=len(vms), rejected=rejected, host_slots=total, high_load_slots=high,
                high_load_ratio=high / total if total else 0, avg_hosts_in_use=used / max(1, last - first),
                placements=host_of)


def read_pred(path):
    p = pd.read_csv(path)
    return {(r.vm_id, int(r.target_time_slot)): float(r.predicted_cpu_mips) for r in p.itertuples()}
