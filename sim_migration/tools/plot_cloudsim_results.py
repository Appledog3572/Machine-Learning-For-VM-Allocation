#!/usr/bin/env python3
"""
CloudSim 遷移測試（sim_migration/test_migration.ps1）的報告用圖表與表格，比較四種方法：
  ML×1 + 主機 ML、ML×1 + 等超載再遷移、ML×1 不遷移、傳統作法（上一格放置 + 等超載再遷移，不用 ML）。
ML×1 = 用 ML 預測的 VM 一小時峰值放置（不乘安全係數）。

用法（在 sim_migration 資料夾裡）：
  python tools/plot_cloudsim_results.py [--results test_out/results_cloudsim.csv] [--out figures]
--results 可給多個檔案（同一個 job 出現兩次時用後面的）。

輸出（--out，預設 figures/）：
  cloudsim_high_load.png       3 組測試資料的高負載率（越低越好）
  cloudsim_cost.png            每個情境的遷移次數、拒絕率、平均使用主機數
  cloudsim_by_type.png         8 種負載型別的高負載率（3 組平均，細線 = 3 組的最小～最大）
  cloudsim_by_type_table.png   同上的數字總表（熱圖），框線 = 該型別最低
  high_load_by_workload.png    和組員 tools/plot_results.py「High-Load Ratio Across Placement Strategies」同樣式的英文圖
  cloudsim_summary.csv         每組測試資料 × 方法：高負載率、遷移次數、拒絕率、主機數
  cloudsim_by_type.csv         每組測試資料 × 型別 × 方法的高負載率
  cloudsim_by_type_table.csv   方法 × 型別的高負載率（3 組平均，和熱圖相同）
  high_load_by_workload.csv    英文圖的數字（比例）
高負載率 = 每個型別先算「高負載的（主機, 時段）÷ 全部（主機, 時段）」，再取 8 個型別的平均（和 Python 報告相同）。
標題與說明裡的結論和百分比都由資料算出來，重跑模擬後會跟著更新。
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator

# ---- 顏色（dataviz 參考調色盤）
SURFACE, INK, INK2 = "#ffffff", "#191919", "#666666"
GRID, BASELINE = "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
             "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
FIG_W = 9.0
TICK_FS, NOTE_FS, PANEL_FS, TITLE_FS, VALUE_FS = 9.2, 9.0, 10.5, 13.0, 8.8
GAP_PX = 2  # 相鄰直條間隔 2px（以 100 dpi 計）

# 類別色 1–4（藍、橘、青綠、黃），依直條相鄰順序用 dataviz 的 validate_palette.js 檢查過
METHODS = {  # id: (名稱, 顏色)；順序固定 = 圖例與直條順序
    "mlp1_clf": ("ML×1 + 主機 ML", "#257de0"),
    "mlp1_mig": ("ML×1 + 等超載再遷移", "#f47230"),
    "mlp1": ("ML×1 不遷移", "#00b894"),
    "lp_mig": ("不用 ML：上一格放置 + 等超載再遷移", "#f2a600"),
}
ORDER = list(METHODS)
PLAIN = {"mlp1_clf": "主機 ML", "mlp1_mig": "等超載再遷移", "mlp1": "不遷移", "lp_mig": "傳統作法"}
TICK = {"mlp1_clf": "主機 ML", "mlp1_mig": "等超載\n再遷移", "mlp1": "不遷移", "lp_mig": "傳統作法\n（不用 ML）"}
HERO, BASE, PLACE = "mlp1_clf", "lp_mig", "ML×1"
DEFINE = "ML×1 = 直接用 ML 預測的 VM 一小時峰值來放置（不乘安全係數）；傳統作法 = 放置看上一格負載、等超載再遷移，完全不用 ML"
EN = {"mlp1_clf": "load-ml + host-ML migration", "mlp1_mig": "load-ml + reactive migration",
      "mlp1": "load-ml (no migration)", "lp_mig": "load-prev + reactive migration"}
EN_NOTE = ["load-ml = place by the ML-predicted 1-hour VM peak (×1.0); load-prev = place by last slot's load."]
TYPES = ["azure", "pressure", "periodic", "bursty", "ramp", "sudden", "mixed", "steady"]
TYPE_ZH = {"azure": "真實 Azure", "pressure": "壓力", "periodic": "週期", "steady": "穩定", "bursty": "突發",
           "ramp": "漸升", "sudden": "驟升", "mixed": "混合"}
SPLITS = ["test1", "test2", "test3"]
NOTE_RATE = "高負載率 = 實際 CPU 負載 > 85% 容量的（主機, 時段）比例，8 種負載型別各算一次再平均；越低越好"
NOTE_MIG = "等超載再遷移 = 主機上一格負載 > 85% 才搬；主機 ML = 主機分類器預測超載機率 > 0.2 就先搬；每台主機每格最多搬 1 台、冷卻 6 格"
NOTE_SETUP = "CloudSim Plus 模擬 480 個情境（3 組測試資料 × 8 種負載型別 × 20 個），8 台主機、每台 8 PE"


def setup():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for n in ["Noto Sans CJK TC", "Microsoft JhengHei", "Noto Sans CJK JP", "PingFang TC"]:
        if n in names:
            plt.rcParams["font.family"] = n
            break
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": BASELINE, "font.size": 9.5, "axes.labelsize": 9.5,
        "xtick.labelsize": TICK_FS, "ytick.labelsize": TICK_FS, "axes.unicode_minus": False,
    })


def load(paths):
    r = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True).drop_duplicates("job", keep="last")
    r = r[r.method.isin(ORDER)]
    missing = [m for m in ORDER if m not in set(r.method)]
    if missing:
        raise SystemExit(f"結果檔裡沒有這些方法：{missing}（讀了 {paths}）")
    g = (r.groupby(["split", "method", "type"])
         .agg(high=("high_load_slots", "sum"), slots=("host_slots", "sum"), mig=("migrations", "sum"),
              rej=("rejected", "sum"), vms=("vms", "sum"), hosts=("avg_hosts_in_use", "mean"), runs=("job", "count"))
         .reset_index())
    g["rate"] = 100 * g.high / g.slots
    s = (g.groupby(["split", "method"])
         .agg(rate=("rate", "mean"), migrations=("mig", "sum"), runs=("runs", "sum"), rejected=("rej", "sum"),
              vms=("vms", "sum"), hosts=("hosts", "mean"))
         .reset_index())
    s["migrations_per_run"] = s.migrations / s.runs
    s["reject_pct"] = 100 * s.rejected / s.vms
    return g, s


def sp(name):
    """中英文之間留空格：名稱開頭或結尾是英數字時，前後補一個空格（例：比 prev 遷移低）。"""
    a = " " if name[:1].isascii() and name[:1].isalnum() else ""
    b = " " if name[-1:].isascii() and name[-1:].isalnum() else ""
    return f"{a}{name}{b}"


def pct_range(fracs):
    a, b = (int(np.floor(100 * f + 0.5)) for f in (min(fracs), max(fracs)))
    return f"{a}%" if a == b else f"{a}～{b}%"


def nice_max(v, step):
    return max(step, float(np.ceil(v / step) * step))


def bar_px():
    return 24 if len(ORDER) <= 3 else 16  # 直條寬（以 100 dpi 計，≤ 24px）；4 種方法時窄一點，組與組之間才留得出空隙


# ---- 標題區：標題（結論）→ 說明 → 圖例，回傳圖表區的上緣（figure 座標）
def header(fig, title, notes, extra=(), legend=True):
    H = fig.get_figheight()
    y = 1 - 0.14 / H
    fig.text(0.012, y, title, fontsize=TITLE_FS, color=INK, ha="left", va="top")
    y -= 0.42 / H
    for line in notes:
        fig.text(0.012, y, line, fontsize=NOTE_FS, color=INK2, ha="left", va="top")
        y -= 0.23 / H
    if legend:
        handles = [Rectangle((0, 0), 1, 1, color=METHODS[m][1]) for m in ORDER] + [h for h, _ in extra]
        labels = [METHODS[m][0] for m in ORDER] + [l for _, l in extra]
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.008, y + 0.03 / H), ncol=len(handles),
                   frameon=False, fontsize=NOTE_FS, handlelength=1.0, handleheight=1.0, borderaxespad=0,
                   columnspacing=1.4, labelcolor=INK)
        y -= 0.30 / H
    return y


# ---- 標記：資料端 4px 圓角、基線端方角（dataviz mark spec）；版面定好之後才畫
def _px_per_unit(ax):
    ax.figure.canvas.draw()
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    return abs(x1 - x0), abs(y1 - y0)


def rounded_bars(ax, x, h, width, colors, radius_px=4.0):
    px_x, px_y = _px_per_unit(ax)
    for xi, hi, c in zip(x, h, colors):
        if not np.isfinite(hi) or hi <= 0:
            continue
        r_px = min(radius_px, width * px_x / 2, hi * px_y / 2)
        left = xi - width / 2
        ax.add_patch(FancyBboxPatch((left, 0), width, hi, boxstyle=f"round,pad=0,rounding_size={r_px / px_x}",
                                    mutation_aspect=px_x / px_y, linewidth=0, facecolor=c, zorder=3))
        ax.add_patch(Rectangle((left, 0), width, min(hi, 2 * r_px / px_y), linewidth=0, facecolor=c, zorder=3))


def grouped_bars(ax, centers, values):
    """每個 x 位置一組，組內依 ORDER 排直條（間隔 2px）。回傳每個方法的直條中心與條寬。"""
    px_x, _ = _px_per_unit(ax)
    w, gap = bar_px() / px_x, GAP_PX / px_x
    pos = {}
    for k, m in enumerate(ORDER):
        xs = np.asarray(centers, dtype=float) + (k - (len(ORDER) - 1) / 2) * (w + gap)
        rounded_bars(ax, xs, values[m], w, [METHODS[m][1]] * len(xs))
        pos[m] = xs
    return pos, w


def style_columns(ax, ymax, ylabel, xlim):
    ax.set_ylim(0, ymax)
    ax.set_xlim(*xlim)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(axis="both", length=0)
    if ylabel:
        ax.set_ylabel(ylabel)


def value_label(ax, x, v, text, ha="center", color=INK):
    ax.annotate(text, (x, v), textcoords="offset points", xytext=(-2 if ha == "right" else 0, 3), ha=ha, va="bottom",
                fontsize=VALUE_FS, color=color, zorder=5)


def fig_high_load(s, out):
    v = s.pivot(index="method", columns="split", values="rate").reindex(index=ORDER, columns=SPLITS)
    notes = [NOTE_RATE, DEFINE, NOTE_MIG, NOTE_SETUP]
    if all(v[x].idxmin() == HERO for x in SPLITS):
        title = f"CloudSim：{PLACE} 放置再加上主機 ML，三組測試資料的高負載率都最低"
        notes.insert(0, "主機 ML 的高負載率" + "、".join(
            f"比{sp(PLAIN[m])}低 {pct_range([1 - v.loc[HERO, x] / v.loc[m, x] for x in SPLITS])}"
            for m in ORDER if m != HERO) + "（3 組測試資料各自比較）")
    else:
        title = f"CloudSim：{PLACE} 放置的各種遷移方式，高負載率（越低越好）"
    fig, ax = plt.subplots(figsize=(FIG_W, 6.4))
    top = header(fig, title, notes)
    style_columns(ax, nice_max(float(v.max().max()) * 1.15, 0.05), "高負載率（%）", (-0.5, len(SPLITS) - 0.5))
    ax.set_xticks(range(len(SPLITS)), [f"{x}（160 個情境）" for x in SPLITS], color=INK)
    fig.tight_layout(rect=(0, 0, 1, top))
    pos, w = grouped_bars(ax, range(len(SPLITS)), {m: v.loc[m].to_numpy() for m in ORDER})
    for x, val in zip(pos[HERO], v.loc[HERO]):  # 只標主角；其他數字見 cloudsim_summary.csv
        value_label(ax, x + w / 2, val, f"{val:.3f}%", ha="right")
    fig.savefig(os.path.join(out, "cloudsim_high_load.png"), dpi=200)
    plt.close(fig)


def fig_cost(s, out):
    a = s.groupby("method").agg(mig=("migrations", "sum"), runs=("runs", "sum"), rej=("rejected", "sum"),
                                vms=("vms", "sum"), hosts=("hosts", "mean")).reindex(ORDER)
    mig, rej, hosts = (a.mig / a.runs).to_numpy(), (100 * a.rej / a.vms).to_numpy(), a.hosts.to_numpy()
    i = {m: k for k, m in enumerate(ORDER)}
    h = i[HERO]
    if BASE:
        b = i[BASE]
        title = (f"CloudSim 成本：主機 ML 每情境遷移 {mig[h]:.2f} 次（傳統作法 {mig[b]:.2f} 次），"
                 f"拒絕率 {rej[h]:.2f}%（傳統作法 {rej[b]:.2f}%）")
    else:
        other = [m for m in ORDER if m != HERO and mig[i[m]] > 0]
        title = f"CloudSim 成本：主機 ML 每個情境平均遷移 {mig[h]:.2f} 次" + "".join(
            f"（{PLAIN[m]} {mig[i[m]]:.2f} 次）" for m in other)
        if np.ptp(rej) < 0.1 and np.ptp(hosts) < 0.05:
            title += "，拒絕率與主機數幾乎相同"
    lo_h, hi_h = f"{hosts.min():.2f}", f"{hosts.max():.2f}"
    span = f"各方法都約 {lo_h} 台" if lo_h == hi_h else f"各方法都在 {lo_h}～{hi_h} 台之間"
    notes = [f"3 組測試資料合計（480 個情境）。主機數的長條從 0 開始：{span}"]
    panels = [("每個情境的遷移次數", mig, "{:.2f}", 0.2), ("拒絕率（%）", rej, "{:.2f}%", 0.5),
              ("平均使用主機數（共 8 台）", hosts, "{:.2f}", 1.0)]
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 4.5))
    top = header(fig, title, notes)
    x = np.arange(len(ORDER))
    for ax, (label, vals, fmt, step) in zip(axes, panels):
        style_columns(ax, nice_max(float(np.nanmax(vals)) * 1.2, step), None, (-0.6, len(ORDER) - 0.4))
        ax.set_title(label, loc="left", fontsize=PANEL_FS, color=INK, pad=6)
        ax.set_xticks(x, [TICK[m] for m in ORDER], color=INK, fontsize=TICK_FS - (0.6 if len(ORDER) > 3 else 0))
    fig.tight_layout(rect=(0, 0, 1, top), w_pad=2.5)
    for ax, (label, vals, fmt, step) in zip(axes, panels):
        px_x, _ = _px_per_unit(ax)
        rounded_bars(ax, x, vals, 24 / px_x, [METHODS[m][1] for m in ORDER])
        for xi, val in zip(x, vals):
            value_label(ax, xi, val, fmt.format(val) if val > 0 else "0", color=INK if val > 0 else INK2)
    fig.savefig(os.path.join(out, "cloudsim_cost.png"), dpi=200)
    plt.close(fig)


def by_type_table(g):
    t = g.groupby(["method", "type"]).rate.mean().unstack().reindex(index=ORDER, columns=TYPES)
    t["avg"] = t.mean(axis=1)
    return t


def fig_by_type(g, out):
    per = g.groupby(["method", "type"]).rate
    mean, lo, hi = (f().unstack().reindex(index=ORDER, columns=TYPES) for f in (per.mean, per.min, per.max))
    r3 = mean.round(3)
    busy = [t for t in TYPES if r3[t].max() > 0]
    zero = [t for t in TYPES if r3[t].max() == 0]
    notes = []
    if all(r3.loc[HERO, t] == r3[t].min() for t in busy):
        title = f"CloudSim 分型別：{METHODS[HERO][0]} 在每個有高負載的型別都是最低"
        for m in ORDER:
            tied = [TYPE_ZH[t] for t in busy if m != HERO and r3.loc[m, t] == r3.loc[HERO, t]]
            if tied:
                title += "（或並列最低）" if "並列" not in title else ""
                notes.append(f"{'、'.join(tied)}：主機 ML 和{sp(PLAIN[m])}並列最低")
    else:
        title = f"CloudSim 分型別：{PLACE} 放置的各種遷移方式"
    if zero:
        notes.append(f"{'、'.join(TYPE_ZH[t] for t in zero)}型別全部都是 0（沒有高負載時段）")
    notes.append("長條 = 3 組測試資料的平均高負載率（%），細線 = 3 組的最小～最大；數字標的是主機 ML")
    fig, ax = plt.subplots(figsize=(FIG_W, 5.8))
    whisker = (Line2D([0], [0], color=INK, linewidth=1.0), "3 組的範圍")
    lines = ["；".join(notes[:-1])] if len(notes) > 1 else []
    top = header(fig, title, lines + notes[-1:], extra=[whisker])
    style_columns(ax, nice_max(float(hi.max().max()) * 1.12, 0.05), "高負載率（%）", (-0.55, len(TYPES) - 0.45))
    ax.set_xticks(range(len(TYPES)), [TYPE_ZH[t] for t in TYPES], color=INK)
    fig.tight_layout(rect=(0, 0, 1, top))
    pos, w = grouped_bars(ax, range(len(TYPES)), {m: mean.loc[m].to_numpy() for m in ORDER})
    for m in ORDER:
        ax.vlines(pos[m], lo.loc[m], hi.loc[m], color=INK, linewidth=1.0, zorder=4)
    for j, t in enumerate(TYPES):
        if t in zero:
            ax.annotate("全部都是 0", (j, 0), textcoords="offset points", xytext=(0, 4), ha="center", va="bottom",
                        fontsize=VALUE_FS, color=INK2)
            continue
        value_label(ax, pos[HERO][j] + w / 2, max(mean.loc[HERO, t], hi.loc[HERO, t]), f"{mean.loc[HERO, t]:.3f}",
                    ha="right")
    fig.savefig(os.path.join(out, "cloudsim_by_type.png"), dpi=200)
    plt.close(fig)


def fig_by_type_table(g, out):
    t = by_type_table(g)
    vals = t.to_numpy()
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    vmax = float(np.nanmax(vals[:, :-1]))
    fig, ax = plt.subplots(figsize=(FIG_W, 2.1 + 0.5 * len(ORDER)))
    H = fig.get_figheight()
    fig.text(0.012, 1 - 0.14 / H, "CloudSim：各負載型別的高負載率（%，3 組測試資料平均，越淺越好）", fontsize=TITLE_FS,
             color=INK, ha="left", va="top")
    fig.text(0.012, 1 - 0.56 / H, "框線 = 該型別最低（顯示到小數第 3 位，並列時都框；4 種方法全部相同的型別不框）", fontsize=NOTE_FS, color=INK2,
             ha="left", va="top")
    im = ax.imshow(vals, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            r, gg, b, _ = cmap(min(v / vmax, 1.0))
            lum = 0.2126 * r + 0.7152 * gg + 0.0722 * b
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=VALUE_FS,
                    color="#ffffff" if lum < 0.5 else INK)
    r3 = np.round(vals, 3)
    for j in range(vals.shape[1]):
        col = r3[:, j]
        if col.max() == col.min():
            continue
        for i in np.flatnonzero(col == col.min()):
            ax.add_patch(Rectangle((j - 0.45, i - 0.40), 0.9, 0.80, fill=False, edgecolor=INK, linewidth=1.6, zorder=5))
    ax.set_xticks(range(vals.shape[1]), [TYPE_ZH[c] for c in TYPES] + ["8 型別平均"], color=INK)
    ax.set_yticks(range(len(ORDER)), [METHODS[m][0] for m in ORDER], color=INK)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_xticks(np.arange(-0.5, vals.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, vals.shape[0], 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.axvline(vals.shape[1] - 1.5, color=SURFACE, linewidth=6)
    for i, m in enumerate(ORDER):  # 列名旁的色塊 = 其他圖裡這個方法的顏色；文字維持墨色
        ax.add_patch(Rectangle((-0.5 - 0.15, i - 0.22), 0.09, 0.44, color=METHODS[m][1], clip_on=False))
    ax.tick_params(axis="y", pad=14)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("高負載率（%）", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, colors=INK2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.85 / H))
    fig.savefig(os.path.join(out, "cloudsim_by_type_table.png"), dpi=200)
    plt.close(fig)


TYPE_EN = {"azure": "Azure (scaled)", "periodic": "Periodic", "steady": "Steady", "ramp": "Stress-Ramp",
           "sudden": "Stress-Sudden", "bursty": "Bursty", "pressure": "Pressure", "mixed": "Mixed"}
TEAM_ORDER = ["azure", "periodic", "steady", "ramp", "sudden", "bursty", "pressure", "mixed"]  # 組員圖的 5 種在前、同順序


def fig_team_style(g, out):
    """仿組員 tools/plot_results.py 的 Graph 3（pandas 長條圖、matplotlib 預設樣式、英文標籤、y = 比例），
    但包含全部 8 種負載型別、顏色用驗證過的類別色。"""
    t = g.groupby(["method", "type"]).rate.mean().unstack()
    pivot = (t.T / 100).reindex(index=TEAM_ORDER, columns=ORDER)
    pivot.index = [TYPE_EN[x] for x in TEAM_ORDER]
    pivot.columns = [EN[m] for m in ORDER]
    pivot.rename_axis("workload").round(6).to_csv(os.path.join(out, "high_load_by_workload.csv"), encoding="utf-8-sig")
    zero = [TYPE_EN[x] for x in TEAM_ORDER if pivot.loc[TYPE_EN[x]].max() == 0]
    with plt.rc_context(matplotlib.rcParamsDefault):
        ax = pivot.plot(kind="bar", figsize=(11, 6), color=[METHODS[m][1] for m in ORDER], zorder=3)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        plt.ylabel("High-Load Ratio")
        plt.xlabel("Workload")
        plt.title("High-Load Ratio Across Placement + Migration Strategies")
        plt.xticks(rotation=15)
        plt.legend(title="Placement + Migration")
        fig = ax.figure
        note = EN_NOTE + [
            "Reactive migration = move a VM after its host exceeds 85% in the previous slot; "
            "host-ML migration = move one when the host classifier predicts overload (P > 0.2).",
            "CloudSim Plus; each workload = 3 test sets × 20 scenarios (8 hosts × 8 PE, 60 VMs); bars = mean of the "
            "3 test sets; Azure curves scaled ×1.5–1.9." + (f" {', '.join(zero)}: no high-load slots for any method."
                                                             if zero else "")]
        fig.text(0.01, 0.012, "\n".join(note), fontsize=7.5, color="#555555", ha="left", va="bottom", linespacing=1.4)
        plt.tight_layout(rect=(0, 0.075, 1, 1))
        plt.savefig(os.path.join(out, "high_load_by_workload.png"), dpi=300)
        plt.close(fig)


def write_tables(g, s, out):
    zh = {m: METHODS[m][0] for m in ORDER}
    rank = {m: i for i, m in enumerate(ORDER)}
    t = s.assign(method_zh=s.method.map(zh), _r=s.method.map(rank)).sort_values(["split", "_r"]).rename(columns={
        "rate": "high_load_pct", "migrations_per_run": "migrations_per_scenario", "hosts": "avg_hosts_in_use",
        "runs": "scenarios"})
    t[["split", "method", "method_zh", "high_load_pct", "migrations", "migrations_per_scenario", "reject_pct",
       "avg_hosts_in_use", "scenarios"]].round(5).to_csv(os.path.join(out, "cloudsim_summary.csv"), index=False,
                                                         encoding="utf-8-sig")
    b = g.assign(method_zh=g.method.map(zh), type_zh=g.type.map(TYPE_ZH), _r=g.method.map(rank),
                 _t=g.type.map({ty: i for i, ty in enumerate(TYPES)})).sort_values(["split", "_t", "_r"]).rename(columns={
        "rate": "high_load_pct", "high": "high_load_slots", "slots": "host_slots", "mig": "migrations",
        "rej": "rejected", "runs": "scenarios"})
    b[["split", "type", "type_zh", "method", "method_zh", "high_load_pct", "high_load_slots", "host_slots",
       "migrations", "rejected", "scenarios"]].round(5).to_csv(os.path.join(out, "cloudsim_by_type.csv"), index=False,
                                                              encoding="utf-8-sig")
    tt = by_type_table(g).rename(columns={**TYPE_ZH, "avg": "8 型別平均"}).round(4)
    tt.insert(0, "method_zh", [zh[m] for m in ORDER])
    tt.index.name = "method"
    tt.to_csv(os.path.join(out, "cloudsim_by_type_table.csv"), encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=[os.path.join("test_out", "results_cloudsim.csv")])
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    setup()
    g, s = load(a.results)
    write_tables(g, s, a.out)
    fig_high_load(s, a.out)
    fig_cost(s, a.out)
    fig_by_type(g, a.out)
    fig_by_type_table(g, a.out)
    fig_team_style(g, a.out)
    print("wrote", a.out, ":", ", ".join(sorted(os.listdir(a.out))))


if __name__ == "__main__":
    main()
