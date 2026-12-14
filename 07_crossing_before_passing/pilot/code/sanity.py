import sys, io, contextlib
import numpy as np, pandas as pd, os
from sklearn.metrics import roc_auc_score
# re-use functions without re-running the analysis: copy minimal defs
exec(open('p3_analysis.py').read().split("# ---------------------------------------------------------------- load PIE test data")[0].split("# ---------------------------------------------------------------- IPCW utilities")[1])
from common import *
PRED=os.path.join(WORK,"preds")
m=pd.read_parquet(os.path.join(ROOT,"pp_pie.parquet")); lm=m[m.split=="test"].reset_index(drop=True)
T,d=lm["T"].values,lm.delta.values
z=np.load(os.path.join(PRED,"pie_cr_GRU_F2_s0.npz")); sc=z["lm_F1"][:,9]
# (1) IPCW AUC == plain AUC when censoring is removed
keep=~((d==0)&(T<10)); 
ref_mask=keep; y=((d==1)&(T<=10))
ctrl=~y
a_plain=roc_auc_score(y[keep],sc[keep]); 
c=np.ones(len(lm)); case,ctrl_,_,_,w=status(T[keep],d[keep],np.ones(keep.sum()),10)
print("plain AUC (censored-before-t removed)",round(a_plain,4)," ipcw on same subset",round(wauc(sc[keep],case,ctrl_,w),4))
print("ipcw AUC on all landmarks",round(ipcw_auc(sc,T,d,c,10),4), " censored-before-2s share", round(((d==0)&(T<10)).mean(),4))
# (2) CR on std windows scored at 2 s vs 4 s
mw=pd.read_parquet(os.path.join(ROOT,"windows_pie.parquet")); std=mw[(mw.split=="test")&(mw.kind=="std")].reset_index(drop=True)
ys=std.y.values
for s in range(3):
    zz=np.load(os.path.join(PRED,f"pie_cr_GRU_F2_s{s}.npz"))
    print("seed",s,"CR std AUC F1@1s/2s/3s/4s",[round(roc_auc_score(ys,zz["std_F1"][:,b-1]),3) for b in (5,10,15,20)])
# (3) JAAD landmark-pooled naive vs AJ at 3 s
mj=pd.read_parquet(os.path.join(ROOT,"pp_jaad.parquet")); 
for name,sub in [("all",mj),("test",mj[mj.split=="test"])]:
    Tj,dj=sub["T"].values,sub.delta.values
    F1=0;S=1
    for u in range(1,16):
        n=(Tj>=u).sum(); d1=((Tj==u)&(dj==1)).sum(); d2=((Tj==u)&(dj==2)).sum(); F1+=S*d1/n; S*=1-(d1+d2)/n
    naive=((dj==1)&(Tj<=15)).mean()
    print("JAAD landmark-pooled",name,len(sub),"AJ CIF3s",round(F1,4),"naive",round(naive,4),"diff pp",round(100*(F1-naive),2),"censored<3s",round(((dj==0)&(Tj<15)).mean(),3))
