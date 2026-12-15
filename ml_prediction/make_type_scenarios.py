#!/usr/bin/env python3
"""
第 20 節：各「資料型別」的情境產生器（主機 ML 訓練與測試共用）。

每個情境的結構都和加壓測資相同（make_pressure_cases.py）：主機 8 台 × 8 PE（每 PE 1000 MIPS），
VM 60 台（1/2/4 PE），在 slot 12–83 陸續到達，壽命 12–48 格，到達前另有 12 格歷史。
只有「每台 VM 的負載曲線」依型別而不同：

  azure    真實 Azure（azure_subset，排除 B 測資用到的 VM）。同一情境的 VM 取同一段日曆時間（保留同步起伏），
           只挑該時段平均使用率 ≥ 20% 的 VM（不夠 60 台時補該時段最忙的）。原始資料太閒（平均 9.9%），不可能讓主機超過 85%，
           所以把整個情境的曲線等比例放大（實測約 1.5–1.9 倍）到平均約 62%（與壓力資料相同），形狀不變，上限 100%。
  pressure 壓力資料（make_pressure_cases.series：穩定 / 週期 / 漸升 / 驟升 四種混合）
  periodic B 的週期公式：0.55 + 0.38·sin(2π·slot/12 + φ) ± 0.02
  steady   B 的穩定公式：base ~ U(0.30, 0.65) ± 0.05
  bursty   B 的突發公式：平時 U(0.25, 0.50)，每隔 4–10 格爆發 2–5 格 U(0.85, 1.0)
  ramp     B 的 stress「漸升」測資裡的 VM 曲線（B_VM測資/generate.py 的 stress_workload）
  sudden   B 的 stress「驟升」測資裡的 VM 曲線
  mixed    每台 VM 從上面 7 種隨機挑一種（同一台主機上會混到不同型別）

資料切分（彼此不重疊，也不和 VM 模型訓練用的 B 種子 100–169 重疊）：
  split  情境種子           Azure 取哪一天   B stress 曲線池的種子
  train  base+0 …           第 0–2 天        20000–20999
  val    base+5000 …        第 3 天          21000–21199
  test1  base+10000 …       第 4 天          22000–22199
  test2  base+15000 …       第 5 天          23000–23199
  test3  base+20000 …       第 6 天          24000–24199

用法：python make_type_scenarios.py --split train --n 50 --out placement_study/types
      → placement_study/types/<split>/<type>/seed_<s>/{hosts,vms,workload,kinds}.csv
"""
import argparse
import importlib.util
import math
import os
import random

import numpy as np
import pandas as pd

import make_pressure_cases as P

HERE = os.path.dirname(os.path.abspath(__file__))
TYPES = ["azure", "pressure", "periodic", "steady", "bursty", "ramp", "sudden", "mixed"]
BASE_TYPES = TYPES[:-1]
TYPE_ZH = {"azure": "真實 Azure", "pressure": "壓力", "periodic": "週期", "steady": "穩定", "bursty": "突發",
           "ramp": "漸升", "sudden": "驟升", "mixed": "混合"}
SPLITS = {"train": (0, (0, 3), 20000, 1000), "val": (5000, (3, 4), 21000, 200),
          "test1": (10000, (4, 5), 22000, 200), "test2": (15000, (5, 6), 23000, 200),
          "test3": (20000, (6, 7), 24000, 200)}
TYPE_SEED_BASE = {t: 100000 * (i + 1) for i, t in enumerate(TYPES)}
AZ_MIN_MEAN, AZ_TARGET, DAY = 20.0, 62.0, 288


def _load_b_generator():
    spec = importlib.util.spec_from_file_location("b_generate", os.path.join(os.path.dirname(HERE), "B_VM測資", "generate.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def b_stress_pool(kind, seed0, n):
    """B 的 stress 測資（漸升 / 驟升）：每個種子 7 台 VM 的曲線，換算成佔 VM 容量的 %。"""
    B = _load_b_generator()
    cap = {vm: cores * mips for vm, _, _, cores, mips, _ in B.STRESS_VMS}
    pool = []
    for s in range(seed0, seed0 + n):
        rows = {}
        for vm, slot, d in B.stress_workload(kind, s):
            rows.setdefault(vm, []).append(d / cap[vm] * 100)
        pool += [np.array(v) for v in rows.values()]
    return pool


def b_formula(kind, vm_key, slots):
    """B 的 periodic / steady / bursty 公式（照抄 generate.py 的 workload()，可產生任意長度）。"""
    rng = random.Random(vm_key)
    base, phase = rng.uniform(0.30, 0.65), rng.uniform(0, math.tau)
    s0 = slots[0]
    burst_start = s0 + rng.randint(3, 9)
    burst_end = burst_start + rng.randint(2, 5)
    out = []
    for slot in slots:
        if kind == "steady":
            u = base + rng.uniform(-0.05, 0.05)
        elif kind == "periodic":
            u = 0.55 + 0.38 * math.sin(math.tau * slot / 12 + phase) + rng.uniform(-0.02, 0.02)
        else:
            if slot == burst_end:
                burst_start = slot + rng.randint(4, 10)
                burst_end = burst_start + rng.randint(2, 5)
            u = rng.uniform(0.85, 1.0) if burst_start <= slot < burst_end else rng.uniform(0.25, 0.50)
        out.append(u * 100)
    return np.array(out)


class Sources:
    def __init__(self, split):
        import cml_common as C
        self.split = split
        _, (d0, d1), bseed, bn = SPLITS[split]
        d = C.load_data(os.path.join("/home/claude/cml/azure_subset", "cpu_readings.csv"),
                        os.path.join("/home/claude/cml/azure_subset", "vms.csv")) if os.path.exists(
            "/home/claude/cml/azure_subset") else C.load_data(os.path.join(HERE, "azure_subset", "cpu_readings.csv"),
                                                              os.path.join(HERE, "azure_subset", "vms.csv"))
        ids = {l.strip() for l in open(os.path.join(HERE, "b_azure_ids.txt"), encoding="utf-8") if l.strip()}
        keep = ~d["vms"]["orig_vmid"].isin(ids).to_numpy()
        self.A = pd.DataFrame(d["avg"][keep].T).ffill().bfill().to_numpy().T
        self.days = (d0, d1)
        self.pools = {k: b_stress_pool(k, bseed, bn) for k in ("ramp", "sudden")}


def make(stype, seed, out, src):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(dict(host_id=[f"h{i + 1:02d}" for i in range(P.HOSTS)], pes=P.HOST_PES, mips_per_pe=P.MIPS,
                      ram_mib=P.HOST_RAM)).to_csv(f"{out}/hosts.csv", index=False, lineterminator="\n")
    starts = np.sort(rng.integers(P.FIRST, P.FIRST + P.ARRIVE_SPAN, P.N_VMS))
    span = P.FIRST + P.ARRIVE_SPAN + 48
    d0, d1 = src.days
    T0 = int(rng.integers(d0 * DAY, d1 * DAY - span))
    used_az, vms, series, kinds = set(), [], [], []
    for i, st in enumerate(starts):
        vid, pes = f"vm{i + 1:02d}", int(rng.choice([1, 2, 4], p=[0.4, 0.4, 0.2]))
        life = int(rng.integers(12, 49))
        kind = str(rng.choice(BASE_TYPES)) if stype == "mixed" else stype
        if kind == "azure":
            a, b = T0 + st - P.HIST, T0 + st + life
            m = src.A[:, a:b].mean(1)
            m[list(used_az)] = -1
            ok = np.flatnonzero(m >= AZ_MIN_MEAN)
            row = int(rng.choice(ok)) if len(ok) else int(np.argmax(m))
            used_az.add(row)
            u = src.A[row, a:b].astype(float)
        elif kind == "pressure":
            pk = str(rng.choice(["steady", "periodic", "ramp", "sudden"], p=[0.35, 0.20, 0.30, 0.15]))
            u = P.series(pk, life + P.HIST, rng)
        elif kind in ("periodic", "steady", "bursty"):
            u = b_formula(kind, f"{src.split}/{seed}/{vid}/{kind}", list(range(st - P.HIST, st + life)))
        else:
            pool = src.pools[kind]
            long_ = [x for x in pool if len(x) >= life + P.HIST]
            if long_:
                x = long_[int(rng.integers(len(long_)))]
            else:
                x = max(pool, key=len)
                life = len(x) - P.HIST
            off = int(rng.integers(0, len(x) - (life + P.HIST) + 1))
            u = x[off:off + life + P.HIST]
        vms.append((vid, int(st), int(st + life), pes, P.MIPS, 2048 * pes))
        series.append(np.asarray(u, dtype=float))
        kinds.append(kind)
    az = [i for i, k in enumerate(kinds) if k == "azure"]
    scale = 1.0
    if az:   # 真實資料等比例放大到平均約 62%（只看壽命內，不含到達前歷史）
        mean = np.mean(np.concatenate([series[i][P.HIST:] for i in az]))
        scale = min(AZ_TARGET / max(mean, 1e-6), 8.0)
        for i in az:
            series[i] = series[i] * scale
    wl = []
    for (vid, st, end, pes, mips, _), u in zip(vms, series):
        for k, s in enumerate(range(st - P.HIST, end)):
            wl.append((vid, s, round(float(np.clip(u[k], 0, 100)) / 100 * pes * mips, 1)))
    pd.DataFrame(vms, columns=["vm_id", "start_slot", "end_slot", "pes", "mips_per_pe", "ram_mib"]).to_csv(
        f"{out}/vms.csv", index=False, lineterminator="\n")
    pd.DataFrame(wl, columns=["vm_id", "time_slot", "actual_cpu_mips"]).to_csv(f"{out}/workload.csv", index=False,
                                                                               lineterminator="\n")
    pd.DataFrame(dict(vm_id=[v[0] for v in vms], kind=kinds, azure_scale=[scale if k == "azure" else 1.0 for k in kinds])
                 ).to_csv(f"{out}/kinds.csv", index=False, lineterminator="\n")


def seeds_for(stype, split, n):
    b = TYPE_SEED_BASE[stype] + SPLITS[split][0]
    return list(range(b, b + n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=list(SPLITS))
    ap.add_argument("--n", type=int, required=True, help="每種型別產生幾組情境")
    ap.add_argument("--types", nargs="+", default=TYPES)
    ap.add_argument("--out", default=os.path.join(HERE, "placement_study", "types"))
    a = ap.parse_args()
    src = Sources(a.split)
    for t in a.types:
        for s in seeds_for(t, a.split, a.n):
            make(t, s, os.path.join(a.out, a.split, t, f"seed_{s}"), src)
    print(f"{a.split}: {len(a.types)} 種型別 × {a.n} 組 → {os.path.join(a.out, a.split)}")


if __name__ == "__main__":
    main()
