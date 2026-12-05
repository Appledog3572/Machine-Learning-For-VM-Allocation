#!/usr/bin/env python3
"""
Alelyani (2026) 改編重現：逐時段（5 分鐘）整合模擬器，含遷移、耗電與 SLA 指標。
A 的 CloudSim 模擬器不支援遷移與耗電，因此用 Python 實作；與論文一樣（論文也是 Python 模擬）。

主機（PM）：8 核、128 GB（Azure VM 平均只用約 11% CPU；8 核讓記憶體放滿時 CPU 約 30–40%，接近論文的使用率範圍）；耗電依 SPECpower HP ProLiant G5（論文表 4；論文以 G5 為主機型號）。
  論文表 4 的 80% 欄印成 192 W，與原始 SPECpower 及前後數值不符，視為誤植，採 129 W。
工作（VM）：jobs.py 產生；CPU 用量 = 核心數 × 平均使用率（每 5 分鐘）；記憶體 = 配置大小（Azure 無使用量）。

每個時段 t：
  1. 移除結束的 VM
  2. 放置當格到達的 VM（同時到達依資源需求大的先放，對應論文的優先序規則）
  3. 演算法若有整合（consolidation）階段，執行之（每 period 格一次）
  4. 以實際用量記錄指標
放置可行條件（所有演算法相同，對應論文式 (1)）：放置後 CPU 估計 ≤ TH × 8 核，且記憶體 ≤ TH × 128 GB。
  CPU 估計：已在跑的 VM 用上一格實際值；剛到的 VM 用到達當格的值（所有演算法一致）。
指標（對應論文表 6）：
  energy_kwh：只計開機主機（至少一台 VM）；SLATAH：主機 CPU 達 100% 的時間比例（對開機時間）的平均；
  PDM：每次遷移造成 0.1 × CPU 用量 × 遷移時間（記憶體 ÷ 4 Gbps）的效能下降，除以該 VM 整個壽命的 CPU 需求，再對 VM 平均；
  SLAv = SLATAH × PDM；AUR：開機主機的平均 CPU 使用率；overloaded：CPU > TH 的（主機, 時段）數；
  underloaded：開機主機中 CPU < LT 的平均台數。
"""
import numpy as np

PM_CORES, PM_MEM = 8.0, 128.0
TH, LT, TYPE2_CAP = 0.75, 0.35, 0.25
BW_GBPS, SLOT_S = 4.0, 300.0
G5 = np.array([93.7, 97, 101, 105, 110, 116, 121, 125, 129, 133, 135])     # W，0%…100%


def power(u):
    u = np.clip(u, 0, 1) * 10
    i = np.minimum(u.astype(int), 9)
    return G5[i] + (G5[i + 1] - G5[i]) * (u - i)


class Sim:
    def __init__(self, jobs, usage, n_pm, types=None, est_override=None):
        """usage[j]：該工作每格的 CPU 核心用量（長度 = length）。types[j] ∈ {1,2,3}，分類後才知道。
        est_override[j]：可選，以預測值取代「上一格」當負載估計（我們的一小時最高值模型）。"""
        self.J, self.U, self.n = jobs, usage, n_pm
        self.types = types if types is not None else np.ones(len(jobs), int)
        self.est_override = est_override
        self.host = np.full(len(jobs), -1)
        self.res = [set() for _ in range(n_pm)]
        self.mem = np.zeros(n_pm)
        self.arr = jobs.arrival.to_numpy(); self.len = jobs.length.to_numpy()
        self.memj = jobs.mem.to_numpy(); self.cores = jobs.cores.to_numpy()
        self.migr = 0; self.degr = np.zeros(len(jobs)); self.rejected = 0
        self.rr = 0

    # ---------- 用量與估計
    def use(self, j, t):
        a = t - self.arr[j]
        return self.U[j][a] if 0 <= a < self.len[j] else 0.0

    def est(self, j, t):
        a = t - self.arr[j]
        if self.est_override is not None and a >= 1:
            return self.est_override[j][a]
        return self.U[j][max(a - 1, 0)] if a >= 1 else self.U[j][0]

    def load(self, p, t, extra=None, minus=None):
        s = sum(self.est(j, t) for j in self.res[p] if j != minus)
        return s + (self.est(extra, t) if extra is not None else 0.0)

    def fits(self, p, j, t):
        return (self.load(p, t, extra=j) <= TH * PM_CORES) and (self.mem[p] + self.memj[j] <= TH * PM_MEM)

    def type2_share(self, p, t, extra=None, minus=None):
        js = [j for j in self.res[p] if j != minus] + ([extra] if extra is not None else [])
        tot = sum(self.est(j, t) for j in js)
        return sum(self.est(j, t) for j in js if self.types[j] == 2) / tot if tot > 0 else 0.0

    def place(self, j, p):
        self.host[j] = p; self.res[p].add(j); self.mem[p] += self.memj[j]

    def remove(self, j):
        p = self.host[j]; self.res[p].discard(j); self.mem[p] -= self.memj[j]; self.host[j] = -1

    def migrate(self, j, p, t):
        self.remove(j); self.place(j, p); self.migr += 1
        self.degr[j] += 0.1 * self.use(j, t) * (self.memj[j] * 8 / BW_GBPS)

    # ---------- 放置規則
    def choose(self, j, t, rule):
        cand = [p for p in range(self.n) if self.fits(p, j, t)]
        if not cand:
            return None
        if rule == "least-loaded-all":                  # 字面解讀：所有主機（含關機）中最空者 → 分散到全部主機
            return min(cand, key=lambda p: (self.load(p, t), p))
        if rule == "least-loaded-active":               # 實務解讀：已開機主機中最空者；都放不下才開新主機
            on = [p for p in cand if self.res[p]]
            return min(on, key=lambda p: (self.load(p, t), p)) if on else cand[0]
        if rule == "first-fit":                         # 傳統 first-fit（固定順序）+ 門檻
            return cand[0]
        if rule == "best-fit":                          # 放置後剩餘 CPU 最少者 + 門檻
            return min(cand, key=lambda p: (PM_CORES - self.load(p, t, extra=j), p))
        if rule == "round-robin":
            for k in range(self.n):
                p = (self.rr + k) % self.n
                if p in cand:
                    self.rr = p + 1
                    return p
        raise ValueError(rule)

    # ---------- 整合階段
    def alelyani_consolidation(self, t, classified):
        active = [p for p in range(self.n) if self.res[p]]
        lm2 = [p for p in active if self.load(p, t) <= LT * PM_CORES]
        lm1 = [p for p in active if p not in lm2]
        for p in lm2:
            for j in sorted(self.res[p]):
                if not classified[j]:
                    continue
                if self.types[j] in (2, 3):
                    order = sorted(lm1, key=lambda q: self.load(q, t))
                    for q in order:
                        if self.fits(q, j, t) and self.type2_share(q, t, extra=j) <= TYPE2_CAP:
                            self.migrate(j, q, t); break
                else:
                    order = sorted(lm1, key=lambda q: -self.load(q, t))
                    for q in order:
                        if self.fits(q, j, t):
                            self.migrate(j, q, t); break
        for p in [p for p in range(self.n) if self.res[p]]:
            if self.type2_share(p, t) >= TYPE2_CAP:
                t2 = [j for j in self.res[p] if self.types[j] == 2 and classified[j]]
                if not t2:
                    continue
                j = max(t2, key=lambda j: self.est(j, t))
                for q in sorted([q for q in range(self.n) if self.res[q] and q != p], key=lambda q: self.load(q, t)):
                    if self.fits(q, j, t) and self.type2_share(q, t, extra=j) <= TYPE2_CAP:
                        self.migrate(j, q, t); break

    def sercon_consolidation(self, t):
        """Sercon（Murtazaev & Oh 2011）：把最空主機上的 VM 全部搬到較滿的主機，全部搬得走才搬（all-or-nothing）。"""
        active = sorted([p for p in range(self.n) if self.res[p]], key=lambda p: -self.load(p, t))
        while len(active) > 1:
            src = active[-1]
            if self.load(src, t) > LT * PM_CORES:
                break
            plan, ok = [], True
            snapshot = {q: (set(self.res[q]), self.mem[q]) for q in active[:-1]}
            for j in sorted(self.res[src], key=lambda j: -self.est(j, t)):
                dst = next((q for q in active[:-1] if self.fits(q, j, t)), None)
                if dst is None:
                    ok = False; break
                self.res[dst].add(j); self.mem[dst] += self.memj[j]; plan.append((j, dst))
            for q, (r, m) in snapshot.items():
                self.res[q], self.mem[q] = r, m
            if not ok:
                break
            for j, dst in plan:
                self.migrate(j, dst, t)
            active = sorted([p for p in range(self.n) if self.res[p]], key=lambda p: -self.load(p, t))

    # ---------- 主迴圈
    def run(self, rule, consolidation=None, period=1, classify_after=1):
        T = int((self.arr + self.len).max())
        by_t = {}
        for j in np.lexsort((-self.cores, self.arr)):
            by_t.setdefault(int(self.arr[j]), []).append(int(j))
        stats = dict(energy_wh=0.0, active_slots=0, util_sum=0.0, over=0, under=0, full=0)
        full_time = np.zeros(self.n); on_time = np.zeros(self.n)
        active_counts = []
        for t in range(T):
            for p in range(self.n):
                for j in [j for j in self.res[p] if t >= self.arr[j] + self.len[j]]:
                    self.remove(j)
            for j in by_t.get(t, []):
                p = self.choose(j, t, rule)
                if p is None:
                    self.rejected += 1
                else:
                    self.place(j, p)
            if consolidation and t % period == 0:
                classified = (t - self.arr) >= classify_after
                if consolidation == "alelyani":
                    self.alelyani_consolidation(t, classified)
                elif consolidation == "sercon":
                    self.sercon_consolidation(t)
            on = [p for p in range(self.n) if self.res[p]]
            active_counts.append(len(on))
            if on:
                u = np.array([sum(self.use(j, t) for j in self.res[p]) / PM_CORES for p in on])
                stats["energy_wh"] += power(u).sum() * SLOT_S / 3600
                stats["util_sum"] += np.minimum(u, 1).sum(); stats["active_slots"] += len(on)
                stats["over"] += int((u > TH).sum()); stats["under"] += int((u < LT).sum())
                stats["full"] += int((u >= 1).sum())
                on_time[on] += 1; full_time[on] += (u >= 1)
        crm = np.array([self.U[j].sum() * SLOT_S for j in range(len(self.J))])
        used = on_time > 0
        slatah = float(np.mean(full_time[used] / on_time[used])) if used.any() else 0.0
        pdm = float(np.mean(self.degr / np.maximum(crm, 1e-9)))
        return dict(energy_kwh=stats["energy_wh"] / 1000, avg_active_pms=float(np.mean(active_counts)),
                    max_active_pms=int(np.max(active_counts)), pms_ever_used=int(used.sum()),
                    AUR_cpu=stats["util_sum"] / max(stats["active_slots"], 1),
                    overloaded_pm_slots=stats["over"], underloaded_avg=stats["under"] / T,
                    SLATAH=slatah, PDM=pdm, SLAv=slatah * pdm, migrations=self.migr, rejected=self.rejected,
                    slots=T)
