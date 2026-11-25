#!/usr/bin/env python3
"""
從 Azure Public Dataset V2 抽出一小份 CPU 使用率子集（給 C 部分訓練用）。

做法：邊下載邊過濾，不把 GB 級的原始檔存到硬碟。
  1. 下載 vmtable（VM 資訊表），挑出整段期間都存活的 VM，隨機抽 N 台。
  2. 依序串流讀取 vm_cpu_readings 分片，只留下被抽中的 VM。
  3. 讀到時間超過指定天數的分片就停止。

只用 Python 標準函式庫，不需要安裝任何套件。

用法：
    python make_azure_subset.py                 # 預設 7 天、500 台 VM
    python make_azure_subset.py --days 3 --vms 300
    python make_azure_subset.py --max-shards 2  # 先試跑，只讀 2 個分片

輸出（在 --out 資料夾）：
    vms.csv          vm_id, orig_vmid, category, core_bucket, memory_bucket, max_cpu, avg_cpu, p95_max_cpu
    cpu_readings.csv vm_id, timestamp, time_slot, min_cpu, max_cpu, avg_cpu
                     （CPU 單位為使用率 %，time_slot = timestamp // 300，即 5 分鐘一格）
"""
import argparse
import csv
import gzip
import io
import os
import random
import sys
import time
import urllib.request

# 資料檔已搬到 GitHub Releases（舊的 Azure Blob 網址會回傳 409）
BASE = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v2"
VMTABLE_URL = BASE + "/trace_data_vmtable_vmtable.csv.gz"
SHARD_URL = BASE + "/trace_data_vm_cpu_readings_vm_cpu_readings-file-{i}-of-195.csv.gz"
SLOT = 300  # 5 分鐘


def open_gz_stream(url):
    """回傳一個可逐行讀取的文字串流（邊下載邊解壓）。"""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    resp = urllib.request.urlopen(req, timeout=120)
    return io.TextIOWrapper(gzip.GzipFile(fileobj=resp), encoding="utf-8", newline="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=7, help="取前幾天的資料（預設 7）")
    ap.add_argument("--vms", type=int, default=500, help="抽幾台 VM（預設 500）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="azure_subset")
    ap.add_argument("--max-shards", type=int, default=195, help="最多讀幾個分片（試跑用）")
    ap.add_argument("--vmtable-url", default=VMTABLE_URL)
    ap.add_argument("--shard-url", default=SHARD_URL, help="分片網址樣板，{i} 會被替換成編號")
    args = ap.parse_args()

    end_ts = int(args.days * 86400)
    os.makedirs(args.out, exist_ok=True)

    # ---------- 1. 讀 vmtable，挑 VM ----------
    # 欄位（無表頭）：vmid, subscriptionid, deploymentid, vmcreated, vmdeleted,
    #                 maxcpu, avgcpu, p95maxcpu, vmcategory, vmcorecountbucket, vmmemorybucket
    print(f"[1/3] 下載 vmtable ...", flush=True)
    candidates = []
    n_total = 0
    for row in csv.reader(open_gz_stream(args.vmtable_url)):
        n_total += 1
        if len(row) < 11:
            continue
        try:
            created, deleted = float(row[3]), float(row[4])
        except ValueError:  # 表頭或格式錯誤的列
            continue
        # 整段期間都存活，才有連續的時間序列可用
        if created <= SLOT and deleted >= end_ts:
            candidates.append(row)
    print(f"      vmtable 共 {n_total:,} 台 VM，整段 {args.days:g} 天都存活的有 {len(candidates):,} 台")
    if not candidates:
        sys.exit("沒有符合條件的 VM，請把 --days 調小。")

    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    chosen = candidates[: args.vms]
    vmid_map = {row[0]: i for i, row in enumerate(chosen)}

    with open(os.path.join(args.out, "vms.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["vm_id", "orig_vmid", "category", "core_bucket", "memory_bucket",
                    "max_cpu", "avg_cpu", "p95_max_cpu"])
        for row in chosen:
            w.writerow([vmid_map[row[0]], row[0], row[8], row[9], row[10], row[5], row[6], row[7]])
    print(f"      已抽出 {len(chosen)} 台，寫入 vms.csv")

    # ---------- 2. 串流讀 CPU 分片 ----------
    # 欄位（無表頭）：timestamp, vmid, mincpu, maxcpu, avgcpu
    print(f"[2/3] 串流讀取 CPU 分片（只保留抽中的 VM，時間 < {end_ts} 秒）...", flush=True)
    out_path = os.path.join(args.out, "cpu_readings.csv")
    n_kept = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["vm_id", "timestamp", "time_slot", "min_cpu", "max_cpu", "avg_cpu"])
        for i in range(1, args.max_shards + 1):
            t0 = time.time()
            ts_min, ts_max, kept_here = None, None, 0
            try:
                stream = open_gz_stream(args.shard_url.format(i=i))
            except Exception as e:
                print(f"      分片 {i} 無法下載：{e}")
                break
            for row in csv.reader(stream):
                try:
                    ts = int(float(row[0]))
                except (ValueError, IndexError):  # 表頭或格式錯誤的列
                    continue
                ts_min = ts if ts_min is None else min(ts_min, ts)
                ts_max = ts if ts_max is None else max(ts_max, ts)
                vid = vmid_map.get(row[1])
                if vid is not None and ts < end_ts:
                    w.writerow([vid, ts, ts // SLOT, row[2], row[3], row[4]])
                    kept_here += 1
            n_kept += kept_here
            print(f"      分片 {i:3d}: 時間 {ts_min/3600:7.1f}h ~ {ts_max/3600:7.1f}h，"
                  f"保留 {kept_here:,} 筆（累計 {n_kept:,}），{time.time()-t0:.0f} 秒", flush=True)
            # 分片依時間排序：整個分片都超過結束時間，後面就不用讀了
            if ts_min is not None and ts_min >= end_ts:
                break

    # ---------- 3. 簡單檢查 ----------
    print("[3/3] 完成。")
    expected = len(chosen) * (end_ts // SLOT)
    print(f"      cpu_readings.csv 共 {n_kept:,} 筆（理想值約 {expected:,}，差距來自缺漏的紀錄）")
    print(f"      檔案大小 {os.path.getsize(out_path)/1e6:.1f} MB，請把 {args.out} 資料夾裡的兩個 csv 傳給我。")


if __name__ == "__main__":
    main()
