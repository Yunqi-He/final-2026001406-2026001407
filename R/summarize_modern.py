"""Recompute all metrics from saved probabilities, then summarize and plot."""
import os
os.environ.setdefault("MPLCONFIGDIR", ".local/matplotlib")
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.calibration import calibration_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_imbalanced_benchmarks import metric, threshold, data

OUT=Path("results/modern"); FIG=Path("results/figures"); FIG.mkdir(exist_ok=True)
LABELS={"custom_hist32":"Custom hist32", "custom_tuned":"Custom tuned", "custom_weighted_leaf3":"Custom weighted leaf",
 "custom_split_weight3":"Custom split weight", "ranger_gini":"ranger Gini", "ranger_hellinger":"ranger Hellinger",
 "ranger_extratrees":"ranger ExtraTrees", "sklearn_rf":"sklearn RF", "rf_balanced":"RF balanced weights",
 "rf_balanced_subsample":"RF balanced per-tree", "ros_rf":"ROS + RF", "rus_rf":"RUS + RF",
 "smotenc_rf":"SMOTE-NC + RF", "balanced_rf":"Balanced RF", "sklearn_extratrees":"sklearn ExtraTrees",
 "fru_vote":"fru votes", "ranger_vote_full":"ranger full votes", "balanced_rf_prior":"Balanced RF + prior"}

def main():
    q=pd.concat([pd.read_csv(OUT/f"quality_{s}_raw.csv") for s in ["r","python","fru"]],ignore_index=True)
    source_predictions = [OUT/f"predictions_{s}.csv" for s in ["r","python","fru"]]
    if all(path.is_file() for path in source_predictions):
        p=pd.concat([pd.read_csv(path) for path in source_predictions],ignore_index=True)
    else:
        # The submission contains one consolidated prediction archive, avoiding duplicates.
        p=pd.read_csv(OUT/"predictions_all.csv.gz")
        p=p[p.method!="balanced_rf_prior"].copy()
    # A training-prior correction with no fitted calibration parameters.
    pi=float(data["train"][1].mean())
    cp=p[p.method=="balanced_rf"].copy(); cp["method"]="balanced_rf_prior"
    cp["probability"]=pi*cp.probability/(pi*cp.probability+(1-pi)*(1-cp.probability))
    p=pd.concat([p,cp],ignore_index=True)
    rows=[]
    for (method,seed),g in p.groupby(["method","seed"]):
        val=g[g.partition=="validation"].sort_values("row_in_partition")
        te=g[g.partition=="test"].sort_values("row_in_partition")
        assert len(val)==len(te)==6000 and val.row_in_partition.nunique()==6000
        assert np.array_equal(val.y,data["validation"][1]) and np.array_equal(te.y,data["test"][1])
        assert np.isfinite(g.probability).all() and g.probability.between(0,1).all()
        source_method="balanced_rf" if method=="balanced_rf_prior" else method
        src=q[(q.method==source_method)&(q.seed==seed)].iloc[0]
        row=src[["seed","threads","n_trees","train_rows","fit_seconds","predict_seconds","resample_seconds"]].to_dict()
        row.update(method=method,threshold=threshold(val.y.to_numpy(),val.probability.to_numpy()))
        for prefix,z,t in [("val",val,row["threshold"]),("test",te,row["threshold"]),("fixed",te,.5)]:
            row.update({prefix+"_"+k:v for k,v in metric(z.y.to_numpy(),z.probability.to_numpy(),t).items()})
        if method!="balanced_rf_prior":
            for col in ["test_ap","val_ap","test_roc_auc","test_cost","fixed_cost"]:
                assert abs(row[col]-src[col])<1e-8,(method,seed,col,row[col],src[col])
        rows.append(row)
    q=pd.DataFrame(rows)
    q["total_seconds"]=q.fit_seconds+q.predict_seconds+q.resample_seconds
    q.to_csv(OUT/"quality_all_raw.csv",index=False)
    p.to_csv(OUT/"predictions_all.csv.gz",index=False,compression="gzip")
    numeric=q.select_dtypes("number").columns.drop(["seed"])
    s=q.groupby("method")[numeric].agg(["mean","std","median"])
    s.columns=[f"{a}_{b}" for a,b in s.columns]
    s=s.sort_values(["val_ap_mean","method"],ascending=[False,True])
    s.to_csv(OUT/"quality_summary.csv")
    winner=s.index[0]
    cost_winner=s.sort_values(["val_cost_mean","method"]).index[0]
    (OUT/"selection.json").write_text(json.dumps(dict(primary="mean validation AP",winner=winner,
        cost_primary="mean validation cost at validation-selected threshold, cFN=5,cFP=1",cost_winner=cost_winner,
        training_positive_prior=pi,all_methods=len(s),seeds=5,
        note="Test data were present in the inherited project; this is not a pristine external holdout."),indent=2))
    speed=pd.concat([pd.read_csv(OUT/f"speed_{z}_raw.csv") for z in ["r","python","fru"]],ignore_index=True)
    speed["comparison_group"]=np.where(speed.method.isin(["fru_vote","ranger_vote_full"]),"native_leaf1","bounded_leaf5")
    speed.to_csv(OUT/"speed_all_raw.csv",index=False)
    ss=speed.groupby(["comparison_group","method","threads"])[["fit_seconds","predict_seconds","total_seconds"]].agg(["median","min","max"])
    ss.columns=[f"{a}_{b}" for a,b in ss.columns]; ss.to_csv(OUT/"speed_summary.csv")
    # Paired, class-stratified bootstrap, one pre-specified seed; conditional on trained fits.
    seed=20261111; rng=np.random.default_rng(20261202)
    def pp(m): return p[(p.method==m)&(p.seed==seed)&(p.partition=="test")].sort_values("row_in_partition").probability.to_numpy()
    yt=data["test"][1]; pos=np.flatnonzero(yt==1); neg=np.flatnonzero(yt==0)
    boot=[]
    for ref in ["sklearn_rf","custom_hist32","balanced_rf"]:
        pa,pb=pp(winner),pp(ref); vals=[]
        for b in range(1000):
            idx=np.concatenate([rng.choice(pos,len(pos)),rng.choice(neg,len(neg))])
            vals.append(average_precision_score(yt[idx],pa[idx])-average_precision_score(yt[idx],pb[idx]))
        boot.append(dict(method=winner,reference=ref,seed=seed,replicates=1000,
             delta_ap=average_precision_score(yt,pa)-average_precision_score(yt,pb),
             ci_low=np.quantile(vals,.025),ci_high=np.quantile(vals,.975)))
    pd.DataFrame(boot).to_csv(OUT/"paired_bootstrap_ap.csv",index=False)
    sensitivity=[]
    for (method,seed),g in p.groupby(["method","seed"]):
        va=g[g.partition=="validation"].sort_values("row_in_partition")
        te=g[g.partition=="test"].sort_values("row_in_partition")
        for c in [1,2,5,10]:
            grid=np.linspace(0,1,201)
            vc=[np.sum((va.probability>=t)&(va.y==0))+c*np.sum((va.probability<t)&(va.y==1)) for t in grid]
            th=grid[np.argmin(vc)]
            sensitivity.append(dict(method=method,seed=seed,cost_fn=c,threshold=th,val_cost=min(vc),
                test_cost=int(np.sum((te.probability>=th)&(te.y==0))+c*np.sum((te.probability<th)&(te.y==1)))))
    pd.DataFrame(sensitivity).to_csv(OUT/"cost_sensitivity.csv",index=False)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    # Figure 7: two fair groups, one thread budget, medians and observed ranges.
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),gridspec_kw={"width_ratios":[2,1]})
    for ax,group in zip(axes,["bounded_leaf5","native_leaf1"]):
        sub=speed[(speed.comparison_group==group)&((speed.threads==8)|(speed.method=="randomForest"))]
        med=sub.groupby("method").fit_seconds.median().sort_values()
        lo=sub.groupby("method").fit_seconds.min().reindex(med.index); hi=sub.groupby("method").fit_seconds.max().reindex(med.index)
        ax.barh([LABELS.get(m,m)+(" (1t)" if m=="randomForest" else " (8t)") for m in med.index],med,
                xerr=[med-lo,hi-med],color="#268a93",capsize=3)
        ax.invert_yaxis()
        if group=="bounded_leaf5":
            ax.set_xscale("log"); ax.set_xlabel("Training seconds (log scale)")
        else:
            upper = max(1.65, 1.10 * hi.max())
            ax.set_xlim(0, upper)
            if upper == 1.65:
                ax.set_xticks([0, .5, 1, 1.5])
            ax.set_xlabel("Training seconds")
        ax.set_title("Depth 16 / leaf 5 budget*" if group=="bounded_leaf5" else "Native leaf 1 voting")
    fig.tight_layout(); fig.savefig(FIG/"fig7_modern_speed.png",dpi=180); plt.close(fig)
    # Figure 8: rank by validation AP, show both data partitions and training-seed SD.
    order=s.index[::-1]
    fig,ax=plt.subplots(figsize=(10,7.6)); yy=np.arange(len(order))
    for off,prefix,color,label in [(-.14,"val","#71879c","Validation"),(.14,"test","#e28b36","Test")]:
        ax.errorbar(s.loc[order,prefix+"_ap_mean"],yy+off,xerr=s.loc[order,prefix+"_ap_std"],fmt="o",color=color,label=label,capsize=2)
    ax.set_yticks(yy,[LABELS[m] for m in order]); ax.set_xlabel("Average precision (mean +/- seed SD)"); ax.legend()
    ax.set_title("18 methods, five matched seeds; ordered by validation AP")
    fig.tight_layout(); fig.savefig(FIG/"fig8_imbalance_ap.png",dpi=180); plt.close(fig)
    # Figure 9: fixed thresholds versus validation thresholds, with Brier score.
    focus=["sklearn_rf","rf_balanced","ros_rf","rus_rf","smotenc_rf","balanced_rf","balanced_rf_prior","custom_hist32","custom_tuned","ranger_gini"]
    fig,axes=plt.subplots(1,2,figsize=(11.5,5))
    zz=s.loc[focus]; yy=np.arange(len(focus))
    axes[0].barh(yy-.16,zz.fixed_cost_mean,height=.3,label="Threshold 0.5",color="#9aa9b5")
    axes[0].barh(yy+.16,zz.test_cost_mean,height=.3,label="Validation threshold",color="#268a93")
    axes[0].set_yticks(yy,[LABELS[m] for m in focus]); axes[0].invert_yaxis(); axes[0].set_xlabel("Test cost: 5 FN + FP"); axes[0].legend(fontsize=8)
    scatter_methods=["sklearn_rf","rf_balanced","ros_rf","rus_rf","smotenc_rf","balanced_rf","balanced_rf_prior"]
    zs=zz.loc[scatter_methods]
    axes[1].scatter(zs.fixed_recall_mean,zs.test_brier_mean,color="#268a93")
    for m,r in zs.iterrows():
        offset=(0,22) if m=="balanced_rf_prior" else (3,4)
        axes[1].annotate(LABELS[m],(r.fixed_recall_mean,r.test_brier_mean),fontsize=7,xytext=offset,textcoords="offset points")
    axes[1].set_xlabel("Recall at threshold 0.5"); axes[1].set_ylabel("Brier score (lower is better)")
    fig.tight_layout(); fig.savefig(FIG/"fig9_cost_calibration.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.8)); ax.plot([0,1],[0,1],"--",color="gray")
    for m in ["sklearn_rf","balanced_rf","balanced_rf_prior","ranger_gini"]:
        obs,pred=calibration_curve(yt,pp(m),n_bins=10,strategy="quantile")
        ax.plot(pred,obs,"o-",label=LABELS[m])
    ax.set(xlabel="Mean predicted probability",ylabel="Observed default rate",title="Reliability plot: seed 20261111, test only")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG/"fig10_reliability.png",dpi=180); plt.close(fig)
    print(s[["val_ap_mean","test_ap_mean","test_brier_mean","test_cost_mean"]].round(4))
    print("PASS: saved probabilities reproduce every R/Python/Fru metric; primary winner",winner,"cost winner",cost_winner)

if __name__=="__main__": main()
