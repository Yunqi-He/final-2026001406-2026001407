"""Rebuild the inherited deterministic cleaning; keep supplied split unchanged."""
import sys
sys.path.append(".local/python")
from pathlib import Path
import pandas as pd
import numpy as np

def cleaned():
    raw=pd.read_excel("data/raw/default_of_credit_card_clients.xls",header=1)
    base=pd.read_csv("data/processed/dataset.csv")
    numeric=base.columns[:20].tolist()
    df=raw[numeric].copy()
    cats={"SEX":raw.SEX, "EDUCATION":raw.EDUCATION.where(raw.EDUCATION.isin([1,2,3,4]),4),
          "MARRIAGE":raw.MARRIAGE.where(raw.MARRIAGE.isin([1,2,3]),3)}
    for group,v in cats.items():
        for c in base.filter(regex="^"+group+"_").columns:
            df[c]=(v==int(c.rsplit("_",1)[1])).astype(int)
    df["target"]=raw.iloc[:,-1]
    pd.testing.assert_frame_equal(base,df,check_dtype=False)
    return df

if __name__=="__main__":
    d=cleaned()
    print(f"PASS: raw XLS reconstructs supplied processed CSV exactly: {d.shape}")
    if "--write" in sys.argv: d.to_csv("data/processed/dataset.csv",index=False)
