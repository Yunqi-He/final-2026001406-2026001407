"""Redraw report charts from the saved CSV files. No model fitting or dataset changes."""
import sys, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.calibration import calibration_curve
here=Path(__file__).resolve().parent
# Keep the paper tied to the Apple M5 dataset. Preview other runs separately.
src=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else here.parent/"results"/"macOS"
out=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else (
    here/"figures" if len(sys.argv)==1 else here.parent/".local"/"report-preview"/src.name)
out.mkdir(parents=True,exist_ok=True)
modern=src/"modern"
font=next((v for v in ["SimSun","Microsoft YaHei","Noto Sans CJK SC","SimHei","Arial Unicode MS"] if v in font_manager.get_font_names()),None)
if not font: raise RuntimeError("Install SimSun, Microsoft YaHei or Noto Sans CJK SC")
ink="#111111"; accent="#214E78"; guide="#666666"
mpl.rcParams.update({"font.family":["Times New Roman",font],"font.size":10,"xtick.labelsize":9,"ytick.labelsize":9.5,
    "pdf.fonttype":42,"text.color":ink,"axes.labelcolor":ink,"axes.edgecolor":"#424242",
    "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,
    "xtick.color":ink,"ytick.color":ink,"xtick.major.size":2.6,"ytick.major.size":2.6,
    "legend.frameon":False,"legend.fontsize":9,"lines.linewidth":1.65,"lines.markersize":5.5})
def chart(figsize):
    fig,axs=plt.subplots(1,2,figsize=figsize)
    for a in axs:
        a.set_axisbelow(True)
        a.grid(axis="y",color="#DEDEDE",lw=.65)
    return fig,axs
def save(fig,name):
    fig.savefig(out/(name+".pdf"),bbox_inches="tight",pad_inches=.045)
    plt.close(fig)
def line(a,x,y,color,marker,label,style="-"):
    a.plot(x,y,style,color=color,marker=marker,markeredgewidth=1.1,markeredgecolor=color,markerfacecolor="white" if style=="--" else color,label=label)
def label(a,title):
    a.set_title(title,loc="center",fontsize=11,pad=9,color=ink)
# Five training seeds: use paired quality-run times, not the separate speed benchmark.
raw=pd.read_csv(modern/"quality_all_raw.csv")
assert raw.groupby("method").size().eq(5).all()
models=[("custom_hist32","自编等权"),("custom_split_weight3","自编仅分裂加权"),
        ("custom_weighted_leaf3","自编分裂与叶均加权"),("ranger_gini","ranger Gini"),
        ("ranger_hellinger","ranger Hellinger"),("sklearn_rf","sklearn 标准森林"),
        ("balanced_rf","平衡随机森林"),("ros_rf","随机过采样"),("smotenc_rf","SMOTE-NC")]
fig,(a,b)=chart((8.15,2.68))
fig.subplots_adjust(wspace=.14)
for ax in (a,b):
    ax.set_yticks(range(len(models)),[x[1] for x in models] if ax==a else ['']*len(models))
    ax.set_ylim(len(models)-.5,-.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=5)
    ax.grid(axis="x",color="#E2E2E2",lw=.6)
for i,(m,title) in enumerate(models):
    g=raw[raw.method==m]
    c,mark=(accent,"o") if i<3 else ((ink,"s") if i<5 else (ink,"D"))
    t=g.fit_seconds+g.resample_seconds
    a.hlines(i,0,t.median(),color=c,lw=1.85)
    a.plot(t.median(),i,mark,color=c)
    a.text(t.median()+.11,i,f"{t.median():.3f}",va="center",fontsize=9.5,color=c)
    b.errorbar(g.test_ap.mean(),i,xerr=g.test_ap.std(),fmt=mark,color=c,lw=1.25,capsize=3)
a.set(xlim=(0,5.3),xticks=[0,1,2,3,4,5])
b.set(xlim=(.541,.573),xticks=[.545,.55,.555,.56,.565,.57])
label(a,"训练与重采样耗时中位数（秒）"); label(b,"测试 AP 均值与种子间标准差")
save(fig,"quality_time")
p=pd.read_csv(src/"exp2_parallel_summary.csv")
fig,(a,b)=chart((8.15,2.38));fig.subplots_adjust(wspace=.27)
for sch,c,m,name,style in [("static",ink,"s","静态","--"),("dynamic",accent,"o","动态","-")]:
    g=p[(p.schedule==sch)&(p.n_trees==1000)].sort_values("threads")
    line(a,g.threads,g.fit_speedup,c,m,name,style)
    xs=np.arange(3)+(-.18 if sch=="static" else .18)
    vals=g.tail_wait_median_sec.to_numpy()[1:]*1000
    b.bar(xs,vals,.33,color="white" if sch=="static" else c,edgecolor=c,lw=.85,hatch="////" if sch=="static" else None,label=name)
    for x,v in zip(xs,vals):
        b.text(x,v+.28,f"{v:.2f}",ha="center",va="bottom",fontsize=9.5,color=c)
a.plot([1,8],[1,8],":",lw=1.4,color=guide,label="理想加速")
a.set(xticks=[1,2,4,8],yticks=[0,2,4,6,8],ylim=(0,8.4),xlabel="线程数")
b.set(xticks=[0,1,2],xticklabels=["2","4","8"],ylim=(0,13.2),xlabel="线程数")
a.legend(loc="upper left",handlelength=1.65,borderaxespad=.15)
b.legend(loc="upper left",ncol=2,handlelength=1.2)
label(a,"训练加速比（倍）");label(b,"最长忙时与平均忙时之差（毫秒）")
save(fig,"parallel")
w=pd.read_csv(src/"exp5_weight_frontier.csv")
fig,(a,b)=chart((8.15,2.47));fig.subplots_adjust(wspace=.29)
x=w.pos_weight
line(a,x,100*w.recall_05_weighted,accent,"o","召回率")
line(a,x,100*w.precision_05_weighted,ink,"s","精确率","--")
line(b,x,w.brier_weighted,accent,"o","加权叶")
line(b,x,w.brier_unweighted,ink,"D","未加权叶","--")
a.set(ylim=(32,72),yticks=[35,45,55,65]);b.set(ylim=(.130,.167),yticks=[.135,.145,.155,.165])
for ax in (a,b):
    ax.set(xticks=x,xlabel="违约样本权重")
    ax.legend(loc="lower right" if ax==a else "upper left",handlelength=1.8)
label(a,"加权叶在阈值 0.5 下的表现（%）");label(b,"相同分裂权重下的 Brier 分数")
save(fig,"weight")
pred=pd.read_csv(modern/"predictions_all.csv.gz")
pred=pred[(pred.seed==20261111)&(pred.partition=="test")]
fig,(a,b)=chart((8.15,2.50));fig.subplots_adjust(wspace=.27)
for ax in (a,b):
    ax.plot([0,.92],[0,.92],":",color=guide,lw=1.4)
    ax.set(xlim=(0,.92),ylim=(0,.92),xticks=[0,.2,.4,.6,.8],yticks=[0,.2,.4,.6,.8],xlabel="组内平均预测概率")
for m,c,mk,title,ax in [("balanced_rf",accent,"s","原始 BRF",a),("balanced_rf_prior",accent,"D","修正后 BRF",b)]:
    for key,col,marker,name,ls in [("sklearn_rf",ink,"o","标准森林","--"),(m,c,mk,title,"-")]:
        t=pred[pred.method==key]
        assert len(t)==6000
        obs,fit=calibration_curve(t.y,t.probability,n_bins=10,strategy="quantile")
        line(ax,fit,obs,col,marker,name,ls)
    ax.legend(loc="upper left",borderaxespad=.2)
label(a,"观测违约率（先验修正前）");label(b,"观测违约率（先验修正后）")
save(fig,"reliability")
