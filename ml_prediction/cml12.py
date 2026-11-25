"""
12 格版本（符合全組 B 測資規定）：每筆預測只用目標時段的前 12 格（t-12 … t-1）。

和第一版（cml_common.py）的差別：
  - 特徵只用最近 12 格；拿掉日週期、分型、核心數、Interactive 類別
  - 所有數值用「使用率 %」= MIPS / (pes × mips_per_pe) × 100，
    所以 Azure 資料（本來就是 %）和 B 的 MIPS 測資可以共用同一個模型
  - 預測目標可選 level（下一格的值）或 delta（下一格 − 上一格）
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

WINDOW = 12
STAT_WINDOWS = (3, 6, 12)


def feature_names():
    names = [f"lag_{j}" for j in range(1, WINDOW + 1)]          # lag_1 = 上一格
    names += ["diff_1", "slope_3", "slope_12"]
    for w in STAT_WINDOWS:
        names += [f"mean_{w}", f"std_{w}", f"min_{w}", f"max_{w}"]
    names += ["last_minus_early9"]
    return names


LAG1 = 0   # lag_1 在特徵中的位置


def _slope(h):
    t = np.arange(h.shape[-1]) - (h.shape[-1] - 1) / 2
    return (h * t).sum(-1) / (t ** 2).sum()


def features_from_windows(W):
    """W: (n, 12) 使用率 %，最後一欄是 t-1。回傳 (n, 28)。"""
    W = np.asarray(W, dtype=float)
    f = [W[:, -j] for j in range(1, WINDOW + 1)]
    f += [W[:, -1] - W[:, -2], _slope(W[:, -3:]), _slope(W)]
    for w in STAT_WINDOWS:
        h = W[:, -w:]
        f += [h.mean(1), h.std(1), h.min(1), h.max(1)]
    f.append(W[:, -1] - W[:, :9].mean(1))
    return np.column_stack(f)


def windows_from_matrix(U, targets):
    """
    U: (V, S) 使用率矩陣（已補值）；targets: 目標時段陣列（每個 >= 12）。
    回傳 X (V*len(targets), 28)、vm 索引、slot。只用 U[:, t-12:t]。
    """
    targets = np.asarray(targets)
    win = sliding_window_view(U, WINDOW, axis=1)      # win[:, k] = U[:, k:k+12]
    W = win[:, targets - WINDOW, :].reshape(-1, WINDOW)
    vi = np.repeat(np.arange(U.shape[0]), len(targets))
    si = np.tile(targets, U.shape[0])
    return features_from_windows(W), vi, si


# ---------------------------------------------------------------- B 的測資格式
def load_team_case(folder):
    """讀 B 的三個 CSV。回傳 vms DataFrame（含 capacity）與 {vm_id: {slot: mips}}。"""
    import os
    vms = pd.read_csv(os.path.join(folder, "vms.csv"))
    vms["capacity"] = vms["pes"] * vms["mips_per_pe"]
    wl = pd.read_csv(os.path.join(folder, "workload.csv"))
    series = {v: dict(zip(g.time_slot, g.actual_cpu_mips)) for v, g in wl.groupby("vm_id")}
    return vms, series


def team_windows(vms, series, targets_mode="lifetime"):
    """
    對每台 VM 產生要預測的 (vm_id, target_slot) 與其前 12 格的使用率 %。
    targets_mode="lifetime"：目標為 [start_slot, end_slot)（交給模擬器用）
    targets_mode="all"     ：目標為所有前 12 格都存在的時段（訓練用，含到達前）
    """
    rows, W, actual = [], [], []
    for _, v in vms.iterrows():
        s = series[v.vm_id]
        cap = v.capacity
        if targets_mode == "lifetime":
            tgts = range(int(v.start_slot), int(v.end_slot))
        else:
            lo = min(s) + WINDOW
            tgts = range(lo, max(s) + 1)
        for t in tgts:
            hist = [s.get(k) for k in range(t - WINDOW, t)]
            if any(h is None for h in hist):
                raise ValueError(f"{v.vm_id} 目標 {t} 缺少前 12 格歷史")
            W.append([h / cap * 100 for h in hist])
            a = s.get(t)
            actual.append(np.nan if a is None else a / cap * 100)
            rows.append((v.vm_id, t, cap))
    meta = pd.DataFrame(rows, columns=["vm_id", "target_time_slot", "capacity"])
    return meta, np.array(W, dtype=float), np.array(actual, dtype=float)


def predict_pct(bundle, X):
    out = bundle["model"].predict(X)
    pred = X[:, LAG1] + out if bundle["target"] == "delta" else out
    return np.clip(pred, 0, 100)
