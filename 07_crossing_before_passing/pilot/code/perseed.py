import numpy as np, pandas as pd, os
from sklearn.metrics import roc_auc_score
exec(open('p3_analysis.py').read().split("# ---------------------------------------------------------------- load PIE test data")[0].split("# ---------------------------------------------------------------- IPCW utilities")[1])
from common import *
PRED=os.path.join(WORK,"preds")
m=pd.read_parquet(os.path.join(ROOT,"pp_pie.parquet")); lm=m[m.split=="test"].reset_index(drop=True); T,d=lm["T"].values,lm.delta.values; c=np.ones(len(lm))
mw=pd.read_parquet(os.path.join(ROOT,"windows_pie.parquet")); std=mw[(mw.split=="test")&(mw.kind=="std")].reset_index(drop=True); ys=std.y.values
rows=[]
for head in ["bstd","blm","blm2","cr","scens"]:
    for fs in ["F0","F1","F2"]:
        for s in range(3):
            z=np.load(os.path.join(PRED,f"pie_{head}_GRU_{fs}_s{s}.npz"))
            if head in("bstd","blm","blm2"): sd,sl=z["std_p"],z["lm_p"]
            else: sd,sl=z["std_F1"][:,19],z["lm_F1"][:,9]
            rows.append(dict(head=head,fs=fs,seed=s,auc_std=roc_auc_score(ys,sd),auc_lm2s=ipcw_auc(sl,T,d,c,10)))
df=pd.DataFrame(rows); df.to_csv(os.path.join(ROOT,"results","pie_gru_per_seed.csv"),index=False)
print(df.pivot_table(index=["head","fs"],columns="seed",values=["auc_std","auc_lm2s"]).round(3).to_string())
