"""Read-only verification; prints findings and raises on inconsistencies."""
from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np
from pypdf import PdfReader

root=Path(__file__).resolve().parent.parent
def verify_results(results):
    q=pd.read_csv(results/"modern/quality_all_raw.csv")
    s=pd.read_csv(results/"modern/quality_summary.csv",index_col="method")
    p=pd.read_csv(results/"modern/predictions_all.csv.gz")
    assert len(q)==90 and q.method.nunique()==18 and not q.duplicated(["method","seed"]).any()
    assert all(q.groupby("method").size()==5)
    assert len(p)==1080000 and not p.duplicated(["method","seed","partition","row_in_partition"]).any()
    assert p.probability.between(0,1).all() and np.isfinite(p.probability).all()
    assert all(p.groupby(["method","seed","partition"]).size()==6000)
    for col in ["val_ap","test_ap","test_brier","fixed_cost","test_cost"]:
        np.testing.assert_allclose(q.groupby("method")[col].mean().reindex(s.index),s[col+"_mean"],atol=1e-10)
    sel=json.loads((results/"modern/selection.json").read_text())
    assert sel["winner"]==s.sort_values(["val_ap_mean","method"],ascending=[False,True]).index[0]
    assert sel["cost_winner"]==s.sort_values(["val_cost_mean","method"]).index[0]
    assert ((q.threshold>=0)&(q.threshold<=1)).all()
    assert np.allclose(q.threshold*200,np.round(q.threshold*200))
    assert len(list((results/"figures").glob("fig*.png")))==10
    rng=pd.read_csv(results/"exp1_rng_correctness.csv")
    assert (rng.loc[rng.rng_mode=="per_tree","max_abs_diff"]==0).all()
    speed=pd.read_csv(results/"modern/speed_all_raw.csv")
    assert len(speed)==66
    assert (speed.groupby(["method","threads"]).size()==3).all()
    for (method,seed),group in p[p.partition=="test"].groupby(["method","seed"]):
        row=q[(q.method==method)&(q.seed==seed)].iloc[0]
        y=group.y.to_numpy()
        a=group.probability.to_numpy()
        idx=np.argsort(-a)
        ends=np.flatnonzero(np.r_[np.diff(a[idx])!=0,True])
        tp=np.cumsum(y[idx])[ends]
        ap=np.dot(np.diff(np.r_[0,tp]),tp/(ends+1))/tp[-1]
        np.testing.assert_allclose([ap, np.mean((a-y)**2),np.sum((a>=0.5)&(y==1))/y.sum()],
                                   [row.test_ap,row.test_brier,row.fixed_recall],rtol=0,atol=1e-10)
        assert 5*np.sum((a<row.threshold)&(y==1))+np.sum((a>=row.threshold)&(y==0))==row.test_cost
    print(f"PASS {results.name}: 18 configurations x 5 seeds, 1,080,000 predictions, metrics, speed and RNG.")

for system in ["macOS", "Windows"]:
    verify_results(root/"results"/system)
checks=pd.read_csv(root/"results/Windows/check_results.csv")
assert len(checks)==320 and checks.groupby(["seed","w","leaf"]).weighted.nunique().eq(2).all()
assert len(checks.drop_duplicates(["seed","w","leaf"]))==160
assert checks[["gain_error","prob_error"]].abs().le(1e-12).all().all()
assert len(PdfReader(root/"report.pdf").pages)==8
for figure in ["parallel","quality_time","weight","reliability"]:
    assert len(PdfReader(root/"report/figures"/(figure+".pdf")).pages)==1
print("PASS: weighted split checks and 8-page report with 4 source figures.")
sp=pd.read_csv(root/"data/processed/splits.csv")
assert hashlib.sha256((root/"data/processed/splits.csv").read_bytes()).hexdigest()=="82f4ec14d62fb3f57823b6f929a4d0334017b3777eb7cf744149b545a85b7f06"
slides=PdfReader(root/"slides.pdf")
assert len(slides.pages)==15
assert len(PdfReader(root/"beamer/assets/unchanged_pages.pdf").pages)==12
for entry in json.loads((root/"beamer/PRESENTATION_INTEGRITY.json").read_text(encoding="utf-8"))["files"]:
    path=root/entry["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==entry["sha256"], path
c=root/"classroom/results"
methods=pd.read_csv(c/"exp5_method_comparison.csv")
scan=pd.read_csv(c/"exp5_weight_frontier.csv")
assert methods.fit_8t_median_sec.round(3).tolist()==[.298,.479,.304,.280,.285]
assert round(scan.serial_1t_sec.sum()/scan.parallel_8t_sec.sum(),2)==6.70
print("PASS: 15 slides, presentation assets and classroom timing data.")
