import matplotlib
import numpy as np
import pandas as pd
import os
RES = "results_" + os.environ["MSIM_EXP"] if os.environ.get("MSIM_EXP") else "results"
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
for f in ("Microsoft JhengHei", "Microsoft YaHei"):
    if any(f == x.name for x in fm.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [f]; break
plt.rcParams["axes.unicode_minus"] = False

names = {"traditional (team baseline)": "傳統(C基準)",
         "team final: ML placement + host RF": "C最終:ML放置+主機ML",
         "best rule-only": "純規則最佳(val)",
         "best rule-only, no migration": "純規則,不遷移",
         "best ML placement + rule migration (team VM model)": "C的ML放置+規則遷移",
         "best rule placement + ML migration": "規則放置+新LightGBM遷移",
         "best new (this experiment)": "新方法最佳(val)",
         "no migration limit (lowest on validation)": "不限遷移次數(val最低)"}
oracle = {"oracle fut12 placement + oracle migration": "oracle:預知未來(參考)"}
fits = {"first-fit, no migration": "first-fit", "first-fit + threshold migration": "first-fit+遷移",
        "best-fit, no migration": "best-fit", "best-fit + threshold migration": "best-fit+遷移",
        "worst-fit, no migration": "worst-fit", "worst-fit + threshold migration": "worst-fit+遷移"}

_tc = pd.read_csv(f"{RES}/test_cases.csv")
N_SPLIT = int(_tc[_tc.method == _tc.method.iloc[0]].groupby("split").size().iloc[0]); N_ALL = 3 * N_SPLIT
bys = pd.read_csv(f"{RES}/test_by_split.csv", header=[0, 1], index_col=0)
bys = bys[bys.index.isin(names)]            # drops "team models retuned" (same config as C final)
ob = pd.read_csv(f"{RES}/oracle_by_split.csv", header=[0, 1], index_col=0)
bys = pd.concat([bys, ob[ob.index.isin(oracle)]])
names = {**names, **oracle}
hp = bys["high_pct"].rename(index=names)
s = pd.read_csv(f"{RES}/test_summary.csv")
o = pd.read_csv(f"{RES}/oracle_summary.csv")
s = pd.concat([s, o])
s = s[s.method.isin(names)].assign(n=lambda d: d.method.map(names))
b = pd.read_csv(f"{RES}/baselines_summary.csv")
b = b[b.method.isin(fits)].assign(n=lambda d: d.method.map(fits))

fig, ax = plt.subplots(1, 2, figsize=(15, 6))
order = hp.mean(axis=1).sort_values().index
y = np.arange(len(order)); h = .26
for i, (sp, c) in enumerate(zip(("test1", "test2", "test3"), ("#4a7", "#47a", "#a74"))):
    ax[0].barh(y + (i - 1) * h, hp.loc[order, sp], h, color=c, label=sp)
ax[0].set_yticks(y, order); ax[0].invert_yaxis(); ax[0].legend()
ax[0].set_xlabel("高負載 %（越低越好）"); ax[0].set_title(f"各測試集的高負載比例（每個測試集 {N_SPLIT} 場景）")

for d, mk, col in ((s, "o", "#357"), (b, "^", "#c84")):
    x = d.mig_per_case.clip(lower=0.05)
    ax[1].scatter(x, d.high_pct, marker=mk, color=col, s=60)
    for xi, yi, n in zip(x, d.high_pct, d.n):
        ax[1].annotate(n, (xi, yi), fontsize=8, xytext=(4, 3), textcoords="offset points")
ax[1].set_xscale("log"); ax[1].grid(alpha=.3)
ax[1].xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
ax[1].set_xlabel("遷移次數/場景（對數軸；不遷移畫在 0.05）"); ax[1].set_ylabel("高負載 %")
ax[1].set_title(f"成本 vs 效果（test1–3 合計 {N_ALL} 場景；三角形 = 經典放置）")
plt.tight_layout(); plt.savefig(f"{RES}/summary.png", dpi=130)
