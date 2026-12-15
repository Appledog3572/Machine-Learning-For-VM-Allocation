#!/usr/bin/env python3
"""
產生「加壓」測資（B 的格式：hosts.csv、vms.csv、workload.csv；每台 VM 有 12 格到達前歷史）。

B 的測資每組只有 4–7 台 VM、一次關鍵放置，放置結果很難分出策略好壞。這裡改成：
  - 主機 6 台（8 PE × 1000 MIPS），VM 60 台（1/2/4 PE），在 6 小時內陸續到達，壽命 1–4 小時
  - VM 平均使用率高（約 50–80%），PE 平均約 75% 被占用，主機常在 85% 門檻附近
  - 負載型態混合：穩定 35%、週期 20%、漸進上升 30%（有前兆，可預測）、突發 15%（無前兆）
  - 上升或突發的時間點隨機，可能落在到達前（歷史看得到）或到達後

用法：python make_pressure_cases.py --out <資料夾> --seeds 1 2 3 4 5
"""
import argparse
import os

import numpy as np
import pandas as pd

HOSTS, HOST_PES, MIPS, HOST_RAM = 8, 8, 1000, 32768
N_VMS, FIRST, ARRIVE_SPAN, HIST = 60, 12, 72, 12


def series(kind, n, rng):
    """長度 n 的使用率 %（含到達前歷史）。"""
    t = np.arange(n)
    if kind == "steady":
        u = np.full(n, rng.uniform(50, 80))
    elif kind == "periodic":
        p = rng.choice([12, 24])
        u = 60 + 25 * np.sin(2 * np.pi * (t + rng.uniform(0, p)) / p)
    else:
        base, peak = rng.uniform(40, 55), rng.uniform(85, 100)
        u = np.full(n, base)
        s = int(rng.integers(HIST - 6, n - 4))                  # 事件起點可在到達前 6 格至壽命末
        rise = int(rng.integers(3, 9)) if kind == "ramp" else 1
        hold = int(rng.integers(4, 17)) if kind == "ramp" else int(rng.integers(3, 9))
        for k in range(n):
            if s <= k < s + rise:
                u[k] = base + (peak - base) * (k - s + 1) / rise
            elif s + rise <= k < s + rise + hold:
                u[k] = peak
            elif s + rise + hold <= k < s + rise + hold + 4:
                u[k] = peak - (peak - base) * (k - s - rise - hold + 1) / 4
    return np.clip(u + rng.normal(0, 2, n), 0, 100)


def make(seed, out):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(dict(host_id=[f"h{i + 1:02d}" for i in range(HOSTS)], pes=HOST_PES, mips_per_pe=MIPS,
                      ram_mib=HOST_RAM)).to_csv(f"{out}/hosts.csv", index=False, lineterminator="\n")
    starts = np.sort(rng.integers(FIRST, FIRST + ARRIVE_SPAN, N_VMS))
    vms, wl = [], []
    kinds = rng.choice(["steady", "periodic", "ramp", "sudden"], N_VMS, p=[0.35, 0.20, 0.30, 0.15])
    for i, (st, kind) in enumerate(zip(starts, kinds)):
        vid, pes = f"vm{i + 1:02d}", int(rng.choice([1, 2, 4], p=[0.4, 0.4, 0.2]))
        end = int(st + rng.integers(12, 49))
        vms.append((vid, int(st), end, pes, MIPS, 2048 * pes))
        u = series(kind, end - st + HIST, rng)
        for k, s in enumerate(range(st - HIST, end)):
            wl.append((vid, s, round(u[k] / 100 * pes * MIPS, 1)))
    pd.DataFrame(vms, columns=["vm_id", "start_slot", "end_slot", "pes", "mips_per_pe", "ram_mib"]).to_csv(
        f"{out}/vms.csv", index=False, lineterminator="\n")
    pd.DataFrame(wl, columns=["vm_id", "time_slot", "actual_cpu_mips"]).to_csv(
        f"{out}/workload.csv", index=False, lineterminator="\n")
    pd.DataFrame(dict(vm_id=[v[0] for v in vms], kind=kinds)).to_csv(f"{out}/kinds.csv", index=False,
                                                                       lineterminator="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    a = ap.parse_args()
    for s in a.seeds:
        make(s, os.path.join(a.out, f"seed_{s}"))
        print("寫出", os.path.join(a.out, f"seed_{s}"))
