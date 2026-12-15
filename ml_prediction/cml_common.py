"""
C 部分（ML 預測）共用函式：讀資料、補齊時間格、VM 分型、建特徵。

時間單位：1 個 time_slot = 5 分鐘（Azure trace 的取樣間隔），一天 = 288 格。
預測目標：下一格（target slot）的平均 CPU 使用率 avg_cpu（%），
          最後依 VM 核心數換算成 MIPS 交給 D。
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

SLOTS_PER_DAY = 288
MIPS_PER_CORE = 1000          # 每個核心的 MIPS；要和 A/D 在 CloudSim Plus 的設定一致
K_LAGS = 12                   # 直接當特徵的歷史格數（1 小時）
ROLL_WINDOWS = (6, 12, 36)    # 滾動統計視窗：30 分、1 小時、3 小時
TYPE_NAMES = ("stable", "periodic", "bursty")


# ---------------------------------------------------------------- 讀資料
def load_data(cpu_path, vms_path):
    cpu = pd.read_csv(cpu_path)
    vms = pd.read_csv(vms_path).sort_values("vm_id").reset_index(drop=True)
    vm_ids = vms["vm_id"].to_numpy()
    n_slots = int(cpu["time_slot"].max()) + 1
    idx = {v: i for i, v in enumerate(vm_ids)}
    V = len(vm_ids)

    avg = np.full((V, n_slots), np.nan)
    mx = np.full((V, n_slots), np.nan)
    rows = cpu["vm_id"].map(idx).to_numpy()
    cols = cpu["time_slot"].to_numpy()
    avg[rows, cols] = cpu["avg_cpu"].to_numpy()
    mx[rows, cols] = cpu["max_cpu"].to_numpy()

    observed = ~np.isnan(avg)
    avg_f = _ffill(avg)
    mx_f = _ffill(mx)
    return dict(vms=vms, vm_ids=vm_ids, n_slots=n_slots,
                avg=avg, avg_f=avg_f, max_f=mx_f, observed=observed)


def _ffill(a):
    """沿時間軸往前補值（缺漏格沿用上一格），開頭缺的用第一個有值的格子補。"""
    df = pd.DataFrame(a.T)
    return df.ffill().bfill().to_numpy().T


def capacity_mips(vms):
    return vms["core_bucket"].astype(float).to_numpy() * MIPS_PER_CORE


# ---------------------------------------------------------------- 切分
def split_slots(n_slots):
    """依時間切成 訓練 / 驗證 / 測試（回傳 val 起點、test 起點）。"""
    days = n_slots / SLOTS_PER_DAY
    if days >= 6:
        test_len, val_len = 2 * SLOTS_PER_DAY, SLOTS_PER_DAY
    else:   # 試跑用的短資料
        test_len, val_len = int(n_slots * 0.25), int(n_slots * 0.15)
    t_test = n_slots - test_len
    t_val = t_test - val_len
    return t_val, t_test


def use_daily(n_slots):
    return n_slots >= 3 * SLOTS_PER_DAY


# ---------------------------------------------------------------- VM 分型（參考 Alelyani 2026）
def vm_type_features(avg_f, end_slot, daily):
    """只用 end_slot 之前的資料，算每台 VM 的行為特徵。"""
    x = avg_f[:, :end_slot]
    mean = x.mean(1) + 1e-6
    cv = x.std(1) / mean                                        # 波動大小
    spiky = (np.percentile(x, 99, 1) - np.median(x, 1)) / mean  # 尖峰相對於平常的程度
    lag = SLOTS_PER_DAY if daily else 12
    xc = x - x.mean(1, keepdims=True)
    num = (xc[:, lag:] * xc[:, :-lag]).mean(1)
    den = xc.var(1) + 1e-9
    acf = num / den                                             # 週期性：和一天前（或 1 小時前）的相關
    return pd.DataFrame(dict(cv=cv, spikiness=spiky, periodicity=acf, mean_cpu=mean))


def classify_vms(avg_f, end_slot, daily, seed=0):
    """
    Alelyani 式做法：用 k-means 把 VM 依使用特徵分 3 群，再依群中心命名：
      週期性最高的群 = periodic；剩下兩群中尖峰程度高的 = bursty；其餘 = stable。
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    f = vm_type_features(avg_f, end_slot, daily)
    X = np.column_stack([np.log1p(f.cv), np.log1p(f.spikiness), f.periodicity])
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=3, n_init=20, random_state=seed).fit(Xs)
    lab = km.labels_
    cen = pd.DataFrame(X).groupby(lab).mean()
    periodic = cen[2].idxmax()
    rest = [c for c in cen.index if c != periodic]
    bursty = max(rest, key=lambda c: cen.loc[c, 1])
    stable = [c for c in rest if c != bursty][0]
    name = {stable: "stable", periodic: "periodic", bursty: "bursty"}
    f["vm_type"] = [name[l] for l in lab]
    return f


# ---------------------------------------------------------------- 特徵
def feature_names(daily):
    names = [f"lag_{j}" for j in range(1, K_LAGS + 1)] + ["max_lag_1", "diff_1", "slope_12"]
    for w in ROLL_WINDOWS:
        names += [f"mean_{w}", f"std_{w}", f"min_{w}", f"max_{w}"]
    names += ["tod_sin", "tod_cos"]
    if daily:
        names += ["day_lag", "day_lag_mean3", "day_lag_next"]
    names += ["type_stable", "type_periodic", "type_bursty", "cores", "interactive"]
    return names


def min_target_slot(daily):
    need = max(K_LAGS, max(ROLL_WINDOWS))
    if daily:
        need = max(need, SLOTS_PER_DAY + 1)
    return need


def build_features(data, types, slots, daily):
    """
    對每台 VM、每個 target slot s，只用 s 之前（<= s-1）的資料建特徵。
    回傳 X (n_vm*len(slots), n_feat)，以及對應的 vm 索引、slot。
    """
    A, M = data["avg_f"], data["max_f"]
    V = A.shape[0]
    slots = np.asarray(slots)
    W = max(K_LAGS, max(ROLL_WINDOWS))
    # hist[v, i, :] = A[v, s_i-W : s_i]（最後一個元素是 s-1）
    win = sliding_window_view(A, W, axis=1)           # win[:, t] = A[:, t:t+W]
    hist = win[:, slots - W, :]                        # (V, n, W)
    feats = []
    for j in range(1, K_LAGS + 1):
        feats.append(hist[:, :, -j])
    feats.append(M[:, slots - 1])
    feats.append(hist[:, :, -1] - hist[:, :, -2])
    h12 = hist[:, :, -12:]
    tt = np.arange(12) - 5.5
    feats.append((h12 * tt).sum(-1) / (tt ** 2).sum())
    for w in ROLL_WINDOWS:
        h = hist[:, :, -w:]
        feats += [h.mean(-1), h.std(-1), h.min(-1), h.max(-1)]
    tod = (slots % SLOTS_PER_DAY) / SLOTS_PER_DAY * 2 * np.pi
    feats += [np.broadcast_to(np.sin(tod), (V, len(slots))), np.broadcast_to(np.cos(tod), (V, len(slots)))]
    if daily:
        d = slots - SLOTS_PER_DAY                      # 昨天同一時間（目標格的一天前）
        feats.append(A[:, d])
        feats.append((A[:, d - 1] + A[:, d] + A[:, np.minimum(d + 1, slots - 1)]) / 3)
        feats.append(A[:, np.minimum(d + 1, slots - 1)])
    vt = types["vm_type"].to_numpy()
    for t in TYPE_NAMES:
        feats.append(np.broadcast_to((vt == t).astype(float)[:, None], (V, len(slots))))
    cores = data["vms"]["core_bucket"].astype(float).to_numpy()
    inter = (data["vms"]["category"] == "Interactive").astype(float).to_numpy()
    feats.append(np.broadcast_to(cores[:, None], (V, len(slots))))
    feats.append(np.broadcast_to(inter[:, None], (V, len(slots))))
    X = np.stack(feats, -1).reshape(V * len(slots), -1)
    vm_idx = np.repeat(np.arange(V), len(slots))
    s_idx = np.tile(slots, V)
    return X, vm_idx, s_idx


def targets(data, vm_idx, s_idx):
    return data["avg"][vm_idx, s_idx]   # 原始值（缺漏為 NaN，評估時排除）
