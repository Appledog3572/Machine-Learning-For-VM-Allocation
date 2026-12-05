#!/usr/bin/env python3
"""
Alelyani (2026) 改編重現：工作（VM）資料。

論文用 Google 叢集資料；我們改用 Azure V2 子集（azure_subset：500 台 VM × 7 天，每 5 分鐘 CPU 最小/平均/最大），
以及 vms.csv 的核心數、記憶體大小（GB）、類別（Interactive / Delay-insensitive）。
這 500 台幾乎都跑滿 7 天，沒有「陸續到達」，所以把每台 VM 的時間序列切成片段當成一個工作：
  - 片段長度：2–24 小時（24–288 格），對數均勻
  - 片段起點：在該 VM 的 7 天內隨機
  - 到達時間：在模擬期間內隨機
VM 依論文的比例分開：40% 給分類器（再依 VM 切 70/10/20 訓練/驗證/測試），60% 給排程實驗，兩邊不重疊。
Azure V2 沒有記憶體使用量的時間序列，記憶體一律用配置大小（這是和論文最大的資料差異）。
"""
import numpy as np
import pandas as pd

SLOT_MIN = 5


def load_azure(cpu="azure_subset/cpu_readings.csv", vms="azure_subset/vms.csv"):
    c = pd.read_csv(cpu)
    v = pd.read_csv(vms).set_index("vm_id")
    ids = np.sort(c.vm_id.unique())
    T = int(c.time_slot.max()) + 1
    mats = {}
    for col in ("min_cpu", "avg_cpu", "max_cpu"):
        m = c.pivot(index="vm_id", columns="time_slot", values=col).reindex(index=ids, columns=range(T))
        mats[col] = m.ffill(axis=1).bfill(axis=1).to_numpy()
    meta = v.loc[ids, ["core_bucket", "memory_bucket", "category"]].reset_index()
    return ids, mats, meta


def split_vms(ids, seed=0):
    """40% 分類器（70/10/20），60% 排程實驗；依 VM 切，避免同一台 VM 的片段同時出現在訓練與測試。"""
    rng = np.random.default_rng(seed)
    p = rng.permutation(len(ids))
    n_cls = int(0.4 * len(ids))
    cls, sched = p[:n_cls], p[n_cls:]
    a, b = int(0.7 * n_cls), int(0.8 * n_cls)
    return dict(train=cls[:a], val=cls[a:b], test=cls[b:], sched=sched)


def make_jobs(rows, mats, meta, n, horizon, rng, min_len=24, max_len=288, max_cores=8):
    """從指定的 VM（列索引）切出 n 個工作片段。超過 max_cores 核的 VM 不用（放不進 8 核主機）。"""
    T = mats["avg_cpu"].shape[1]
    rows = [r for r in rows if meta.core_bucket[r] <= max_cores]
    jobs = []
    for j in range(n):
        r = int(rng.choice(rows))
        L = int(np.exp(rng.uniform(np.log(min_len), np.log(max_len))))
        o = int(rng.integers(12, T - L))                 # 前面保留 12 格歷史（給一小時最高值模型用）
        jobs.append(dict(job=j, row=r, offset=o, length=L, arrival=int(rng.integers(0, horizon)),
                         cores=int(meta.core_bucket[r]), mem=float(meta.memory_bucket[r]),
                         interactive=int(meta.category[r] == "Interactive")))
    jobs = pd.DataFrame(jobs).sort_values(["arrival", "job"]).reset_index(drop=True)
    return jobs


def series(job, mats, col="avg_cpu"):
    return mats[col][job.row, job.offset:job.offset + job.length]


def label_features(jobs, mats):
    """k-means 標籤用的「整段」特徵（論文：最大使用率與總執行時間；我們再加平均、p95 與記憶體）。"""
    f = []
    for j in jobs.itertuples():
        a, mx = series(j, mats), series(j, mats, "max_cpu")
        f.append([a.max(), a.mean(), np.percentile(mx, 95), j.mem, np.log(j.length)])
    return np.array(f)


def early_features(jobs, mats, k):
    """分類器輸入：到達後前 k 格（每格 5 分鐘）的觀測，加上靜態屬性。不含任何未來資訊。"""
    f = []
    for j in jobs.itertuples():
        a = series(j, mats)[:k]; lo = series(j, mats, "min_cpu")[:k]; hi = series(j, mats, "max_cpu")[:k]
        slope = np.polyfit(np.arange(k), a, 1)[0] if k > 1 else 0.0
        f.append([a.mean(), a.std(), a.max(), a.min(), lo.min(), hi.max(), hi.mean(), (hi - lo).mean(), slope,
                  np.log2(j.cores), np.log2(j.mem), j.interactive])
    return np.array(f)


EARLY_NAMES = ["avg_mean", "avg_std", "avg_max", "avg_min", "min_min", "max_max", "max_mean", "range_mean", "slope",
               "log2_cores", "log2_mem_gb", "interactive"]
