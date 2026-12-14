"""Established imbalance methods, fixed split and five matched seeds; CPU only."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", ".local/matplotlib")
import sys, json, time, platform, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, imblearn
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.preprocessing import StandardScaler
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.under_sampling import RandomUnderSampler
from joblib import parallel_backend

OUT = Path("results/modern")
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = list(range(20261111, 20261116))
df = pd.read_csv("data/processed/dataset.csv")
sp = pd.read_csv("data/processed/splits.csv")
assert len(df) == len(sp) == 30000 and sp.row_id.nunique() == len(df)
assert set(sp.row_id) == set(range(len(df))) and not df.isna().any().any()
features = df.columns.drop("target").tolist()
parts = {p: sp.loc[sp.partition == p, "row_id"].to_numpy() for p in ["train", "validation", "test"]}
data = {p: (df.loc[idx, features].to_numpy(dtype=np.float32), df.loc[idx, "target"].to_numpy()) for p, idx in parts.items()}
X, y = data["train"]
Xe = np.concatenate([data["validation"][0], data["test"][0]])

def audit():
    rows = []
    for p, idx in parts.items():
        q = df.iloc[idx]
        rows.append(dict(partition=p, rows=len(q), positive=int(q.target.sum()),
                         prevalence=q.target.mean(), missing=int(q.isna().sum().sum()),
                         repeated_feature_rows=int(q.duplicated(features).sum())))
    pd.DataFrame(rows).to_csv(OUT / "data_audit.csv", index=False)
    h = pd.util.hash_pandas_object(df[features], index=False)
    cross = {}
    for a, b in [("train","validation"),("train","test"),("validation","test")]:
        cross[f"{a}_vs_{b}_rows_in_second"] = int(h.iloc[parts[b]].isin(h.iloc[parts[a]]).sum())
    (OUT / "data_audit_details.json").write_text(json.dumps({
        "cross_partition_identical_feature_rows": cross,
        "data_sha256": hashlib.sha256(Path("data/processed/dataset.csv").read_bytes()).hexdigest(),
        "splits_sha256": hashlib.sha256(Path("data/processed/splits.csv").read_bytes()).hexdigest(),
        "note": "Inherited fixed split retained. Identical feature rows are not proven identical persons. No customer ID in processed file."
    }, indent=2))

def threshold(yv, pv):
    grid = np.linspace(0, 1, 201)
    cost = [np.sum((pv >= t) & (yv == 0)) + 5*np.sum((pv < t) & (yv == 1)) for t in grid]
    return float(grid[np.argmin(cost)])

def metric(ytrue, p, t):
    pred = p >= t
    tp = int(np.sum(pred & (ytrue == 1))); fp = int(np.sum(pred & (ytrue == 0)))
    fn = int(np.sum(~pred & (ytrue == 1))); tn = int(np.sum(~pred & (ytrue == 0)))
    precision = tp/(tp+fp) if tp+fp else 0
    recall = tp/(tp+fn)
    return dict(roc_auc=roc_auc_score(ytrue,p), ap=average_precision_score(ytrue,p),
                brier=brier_score_loss(ytrue,p), precision=precision, recall=recall,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
                cost=5*fn+fp, balanced_accuracy=(recall+tn/(tn+fp))/2,
                tp=tp,fp=fp,fn=fn,tn=tn)

def smotenc_data(seed):
    # Collapse one-hot groups so SMOTE-NC never creates fractional dummy categories.
    z = pd.DataFrame(X, columns=features)
    numeric = [c for c in features if not c.startswith(("SEX_","EDUCATION_","MARRIAGE_"))]
    z = z[numeric].copy()
    for group in ["SEX", "EDUCATION", "MARRIAGE"]:
        cols = [c for c in features if c.startswith(group+"_")]
        block = pd.DataFrame(X,columns=features)[cols]
        assert np.all(block.sum(axis=1) == 1)
        z[group] = np.argmax(block.to_numpy(), axis=1)
    cat = [c for c in z if c.startswith("PAY_") and not c.startswith("PAY_AMT")] + ["SEX","EDUCATION","MARRIAGE"]
    cont = [c for c in z if c not in cat]
    scale = StandardScaler()
    z[cont] = scale.fit_transform(z[cont])
    zr, yr = SMOTENC(categorical_features=[z.columns.get_loc(c) for c in cat],
                     random_state=seed, sampling_strategy=1.0, k_neighbors=5).fit_resample(z,y)
    zr[cont] = scale.inverse_transform(zr[cont])
    result = pd.DataFrame(index=zr.index)
    for c in numeric: result[c] = zr[c]
    for group in ["SEX","EDUCATION","MARRIAGE"]:
        cols = [c for c in features if c.startswith(group+"_")]
        for k,c in enumerate(cols): result[c] = (zr[group] == k).astype(float)
    return result[features].to_numpy(dtype=np.float32), yr

def model_for(method,seed,jobs=8,trees=500):
    kw = dict(n_estimators=trees,max_depth=16,min_samples_leaf=5,max_features=5,n_jobs=jobs,random_state=seed)
    if method == "balanced_rf":
        return BalancedRandomForestClassifier(**kw, sampling_strategy="all", replacement=True, bootstrap=False)
    if method == "sklearn_extratrees": return ExtraTreesClassifier(**kw,bootstrap=True)
    weight = {"rf_balanced":"balanced", "rf_balanced_subsample":"balanced_subsample"}.get(method)
    return RandomForestClassifier(**kw,bootstrap=True,class_weight=weight)

def peak_rss_mib():
    """Peak resident memory of the Python process in MiB."""
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 1024)

def run():
    audit()
    methods = ["sklearn_rf","rf_balanced","rf_balanced_subsample","ros_rf","rus_rf","smotenc_rf","balanced_rf","sklearn_extratrees"]
    records=[]; predictions=[]
    # Warmup excluded, then five matched seeds with seeded shuffled method order.
    with parallel_backend("threading"):
        model_for("sklearn_rf",SEEDS[0],trees=20).fit(X,y)
        for seed in SEEDS:
            order = np.random.default_rng(seed).permutation(methods)
            for method in order:
                t0=time.perf_counter()
                if method == "ros_rf": xr,yr=RandomOverSampler(random_state=seed).fit_resample(X,y)
                elif method == "rus_rf": xr,yr=RandomUnderSampler(random_state=seed).fit_resample(X,y)
                elif method == "smotenc_rf": xr,yr=smotenc_data(seed)
                else: xr,yr=X,y
                rt=time.perf_counter()-t0
                model=model_for(method,seed)
                t0=time.perf_counter(); model.fit(xr,yr); ft=time.perf_counter()-t0
                t0=time.perf_counter(); prob=model.predict_proba(Xe)[:,1]; pt=time.perf_counter()-t0
                pv,pe=np.split(prob,2); t=threshold(data["validation"][1],pv)
                row=dict(method=method,seed=seed,threads=8,n_trees=500,train_rows=len(xr),
                         fit_seconds=ft,predict_seconds=pt,resample_seconds=rt,threshold=t)
                for prefix,yt,p,th in [("val",data["validation"][1],pv,t),("test",data["test"][1],pe,t),("fixed",data["test"][1],pe,.5)]:
                    row.update({prefix+"_"+k:v for k,v in metric(yt,p,th).items()})
                records.append(row)
                for p,pr in [("validation",pv),("test",pe)]:
                    predictions.append(pd.DataFrame(dict(method=method,seed=seed,partition=p,
                        row_in_partition=np.arange(6000),y=data[p][1],probability=pr)))
                pd.DataFrame(records).to_csv(OUT/"quality_python_raw.csv",index=False)
                print(f"{method} seed={seed} fit={ft:.3f}s valAP={row['val_ap']:.4f} testAP={row['test_ap']:.4f}",flush=True)
    pd.concat(predictions).to_csv(OUT/"predictions_python.csv",index=False)
    # Dedicated standard-engine speed benchmark, same forest budget, randomized order.
    speed=[]
    cases=[(m,j) for m in ["sklearn_rf","sklearn_extratrees"] for j in [1,4,8]]
    with parallel_backend("threading"):
        for rep in range(1,4):
            for idx in np.random.default_rng(5000+rep).permutation(len(cases)):
                m,j=cases[idx]; model=model_for(m,SEEDS[0],jobs=j)
                t0=time.perf_counter(); model.fit(X,y); ft=time.perf_counter()-t0
                t0=time.perf_counter(); p=model.predict_proba(Xe)[:,1]; pt=time.perf_counter()-t0
                speed.append(dict(method=m,threads=j,rep=rep,fit_seconds=ft,predict_seconds=pt,total_seconds=ft+pt,
                                  val_ap=average_precision_score(data["validation"][1],p[:6000]),
                                  test_ap=average_precision_score(data["test"][1],p[6000:])))
                pd.DataFrame(speed).to_csv(OUT/"speed_python_raw.csv",index=False)
                print(f"speed rep={rep} {m} {j}t fit={ft:.3f}s",flush=True)
    env=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),machine=platform.machine(),
             sklearn=sklearn.__version__,imblearn=imblearn.__version__,numpy=np.__version__,pandas=pd.__version__,
             seeds=SEEDS,threads=8,n_trees=500,primary_selection="mean validation AP, descending; ties method name",
             cost_fn=5,cost_fp=1,threshold_grid="0..1 by 0.005; ties choose smaller threshold",
             peak_rss_mib=peak_rss_mib(),
             timing="single active experiment process; warmup excluded; fit and predict 12000 rows separately")
    (OUT/"python_environment.json").write_text(json.dumps(env,indent=2))

if __name__ == "__main__": run()
