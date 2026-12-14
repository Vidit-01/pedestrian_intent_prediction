"""P5a: reproduce the temporal-validity reference's phase-matched numbers from its released arrays (data only; none of its code is executed)."""
import numpy as np, pickle, json, os
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
REF = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot\ref_tv"
d = os.path.join(REF, "data", "pie_phase_matched_trainonly")
class SafeUnpickler(pickle.Unpickler):
    """Refuses every global (class/function) lookup: only plain dict/list/str/int/float/None can load."""
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


X = np.load(os.path.join(d, "X.npy"), allow_pickle=False); y = np.load(os.path.join(d, "y.npy"), allow_pickle=False)
meta = SafeUnpickler(open(os.path.join(d, "meta.pkl"), "rb")).load()
sid = np.array([m["set_id"] for m in meta]); te = np.array([m["to_end"] for m in meta], float)
tr = np.isin(sid, ["set01", "set02", "set04"]); va = np.isin(sid, ["set05", "set06"]); tt = sid == "set03"
print("X", X.shape, "pos", y.sum(), "neg", (y == 0).sum(), "splits", tr.sum(), va.sum(), tt.sum())
print("to_end AUC overall %.4f (ref 0.7919); train %.4f val %.4f test %.4f (ref .7664/.8007/.8241)" % (
    roc_auc_score(y, te), roc_auc_score(y[tr], te[tr]), roc_auc_score(y[va], te[va]), roc_auc_score(y[tt], te[tt])))
pw = float((y[tr] == 0).sum() / (y[tr] == 1).sum())
ref = json.load(open(os.path.join(REF, "experiments", "02_model_comparison", "phase_matched_trainonly_results.json")))["results"]
for name, sel in (("LR bbox + ego-speed (80)", lambda Z: Z), ("LR ego-speed only (16)", lambda Z: Z[:, :, 4:5]), ("LR bbox only (64)", lambda Z: Z[:, :, :4])):
    A, B = sel(X[tr]).reshape(tr.sum(), -1), sel(X[tt]).reshape(tt.sum(), -1)
    sc = StandardScaler().fit(A)
    lr = LogisticRegression(max_iter=5000, class_weight={0: 1.0, 1: pw}).fit(sc.transform(A), y[tr])
    a = roc_auc_score(y[tt], lr.predict_proba(sc.transform(B))[:, 1])
    print(f"{name:28s} mine {a:.4f}  reference {ref[name]['mean_sd']['auc'][0]:.4f}  diff {a-ref[name]['mean_sd']['auc'][0]:+.4f}")
