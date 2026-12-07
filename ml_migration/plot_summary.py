import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
for f in ("Microsoft JhengHei","Microsoft YaHei"):
    if any(f==x.name for x in fm.fontManager.ttflist):
        plt.rcParams["font.sans-serif"]=[f]; break
plt.rcParams["axes.unicode_minus"]=False
d=pd.read_csv("results/test_summary.csv")
names={"traditional (team baseline)":"傳統(C基準)","team final: ML placement + host RF":"C最終:ML放置+RF",
"best rule-only":"純規則(max12+門檻)","best rule-only, no migration":"純規則,不遷移",
"best ML placement + rule migration (team VM model)":"ML放置+規則遷移",
"best rule placement + ML migration":"規則放置+新LightGBM",
"best of team models, knobs retuned":"C模型重調參",
"best new (this experiment)":"新模型(同上)","lowest overload on validation, any cost":"驗證最低(不限成本)"}
d=d[~d.method.isin(["best new (this experiment)","best rule-only, no migration"])].copy()
d["n"]=d.method.map(names)
d=d.sort_values("high_pct",ascending=False)
fig,ax=plt.subplots(1,2,figsize=(13,5))
col=["#c44" if "傳統" in n else "#357" if "新LightGBM" in n else "#888" for n in d.n]
ax[0].barh(d.n,d.high_pct,color=col); ax[0].set_xlabel("高負載 % (test2+test3, 320場景)")
for i,v in enumerate(d.high_pct): ax[0].text(v,i,f" {v:.3f}",va="center")
ax[1].scatter(d.mig_per_case,d.high_pct,c=col,s=70)
for _,r in d.iterrows(): ax[1].annotate(r.n,(r.mig_per_case,r.high_pct),fontsize=8,xytext=(4,4),textcoords="offset points")
ax[1].set_xlabel("遷移次數/場景"); ax[1].set_ylabel("高負載 %"); ax[1].set_title("成本 vs 效果")
ax[0].set_title("測試集高負載比例(越低越好)")
plt.tight_layout(); plt.savefig("results/summary.png",dpi=130)
