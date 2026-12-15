#!/usr/bin/env python3
"""第 21 節：重訓「VM 一小時峰值」模型，Azure 只用第 0–2 天（和主機 ML 的訓練切分一致），
讓第 4–6 天的真實資料測試不會被模型事先看過。演算法與參數沿用 models/universal_peak1h.joblib。
用法：python train_peak_clean.py --gen <gen_univ> --azure <azure_subset>  → models/universal_peak1h_d012.joblib"""
import argparse, os, time
import joblib, numpy as np
import cml_common as C, univ as U, univ_peak as UP

ap = argparse.ArgumentParser()
ap.add_argument("--gen", required=True)
ap.add_argument("--azure", default="azure_subset")
ap.add_argument("--days", type=int, default=3, help="Azure 只用前幾天（預設 3 = 第 0–2 天）")
a = ap.parse_args()
t0 = time.time()
ref = joblib.load("models/universal_peak1h.joblib")
H, fs, family, params = ref["horizon"], ref["features"], ref["model_name"], ref["params"]
data = C.load_data(os.path.join(a.azure, "cpu_readings.csv"), os.path.join(a.azure, "vms.csv"))
ids = {l.strip() for l in open("b_azure_ids.txt", encoding="utf-8") if l.strip()}
keep = ~data["vms"]["orig_vmid"].isin(ids).to_numpy()
Ua, Ya = data["avg_f"][keep], data["avg"][keep]
SPD = C.SLOTS_PER_DAY
rng = np.random.default_rng(42)
parts = {"Azure": U.sample(*UP.peak_xy(Ua, Ya, np.arange(U.WIN, a.days * SPD - H), H), 70000, rng)}
for name in U.SYN:
    parts[name] = UP.team_peak_xy([os.path.join(a.gen, U.SYN[name], f"seed_{s}") for s in range(100, 170)], H)
W = np.vstack([v[0] for v in parts.values()]); y = np.concatenate([v[1] for v in parts.values()])
model = UP.build_model(family, params, 42).fit(U.FEATS[fs](W), y - W[:, -1])
out = "models/universal_peak1h_d012.joblib"
joblib.dump(dict(model=model, model_name=family, params=params, features=fs, target="delta", window=U.WIN, horizon=H,
                 predicts="max over the next horizon slots", n_train=int(len(y)),
                 note=f"Azure 只用第 0–{a.days - 1} 天"), out, compress=3)
print(f"[{time.time() - t0:.0f}s] {family} {params}，{len(y):,} 筆 → {out}")
