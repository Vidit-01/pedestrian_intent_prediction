"""PR-12: compare fresh-process REPRO runs with the stored TRAIN/TEST extraction (s, s_unhooked, features)."""
import glob, json, os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, "outputs")
def feats(d, keys):
    out = {}
    for p in sorted(glob.glob(os.path.join(O, d, "features", "*.npz"))):
        z = np.load(p); ks = [str(k) for k in z["keys"]]
        idx = [i for i, k in enumerate(ks) if k in keys]
        if idx:
            Q = z["Q"]
            for i in idx: out.setdefault(ks[i], {})["Q"] = Q[i].astype(np.float32)
        if "vis_keys" in z.files:
            vk = [str(k) for k in z["vis_keys"]]; idx = [i for i, k in enumerate(vk) if k in keys]
            if idx:
                E, V = z["ENC"], z["VIS"]
                for i in idx: out.setdefault(vk[i], {}).update(ENC=E[i].astype(np.float32), VIS=V[i].astype(np.float32))
    return out
rep = {}
for sp in ["train", "test"]:
    new = pd.read_parquet(os.path.join(O, f"repro-{sp}", f"passes_REPRO_{sp.upper()}.parquet")).set_index("key")
    old = pd.read_parquet(os.path.join(O, sp, f"passes_{sp.upper()}.parquet")).set_index("key")
    k = list(new.index); o = old.loc[k]
    mism = set(old.index[old.d_cached > 2e-2])
    ds = (new.s - o.s).abs()
    dh = (new.s - new.s_unhooked).abs()
    Fn, Fo = feats(f"repro-{sp}", set(k)), feats(sp, set(k))
    fd = {n: max(float(np.abs(Fn[x][n] - Fo[x][n]).max()) for x in k if n in Fn[x] and n in Fo[x]) for n in ["Q", "ENC", "VIS"]}
    fexact = {n: float(np.mean([np.array_equal(Fn[x][n], Fo[x][n]) for x in k if n in Fn[x] and n in Fo[x]])) for n in ["Q", "ENC", "VIS"]}
    sm = json.load(open(os.path.join(O, f"repro-{sp}", "summary.json")))
    r = dict(n=len(k), n_mismatched_passes=len(mism & set(k)),
             fresh_vs_stored=dict(max_abs_ds=float(ds.max()), share_exact=float((ds == 0).mean()),
                                  max_ds_on_mismatched=float(ds[[x for x in k if x in mism]].max()),
                                  features_max_abs=fd, features_share_exact=fexact),
             hooked_vs_unhooked=dict(n=int(new.s_unhooked.notna().sum()), max=float(dh.max()),
                                     on_mismatched=float(dh[[x for x in k if x in mism]].max())),
             fresh_vs_cached_on_mismatched=dict(min=float((new.s - new.s_cached).abs()[[x for x in k if x in mism]].min()),
                                                max=float((new.s - new.s_cached).abs()[[x for x in k if x in mism]].max())),
             within_run_determinism=sm["determinism"], n_retry=sm["n_retry"], n_missing=sm["n_missing"],
             retry_in_old=int(o.retry_fp32_vision.sum()), retry_in_new=int(new.retry_fp32_vision.sum()),
             retry_disagree=int((o.retry_fp32_vision != new.retry_fp32_vision).sum()))
    nonexact = ds[ds > 0]
    r["non_exact_passes"] = {x: dict(ds=float(nonexact[x]), old_retry=bool(o.at[x, "retry_fp32_vision"]), new_retry=bool(new.at[x, "retry_fp32_vision"])) for x in nonexact.index}
    rep[sp] = r
    print(sp, json.dumps({kk: v for kk, v in r.items() if kk != "non_exact_passes"}, indent=1, default=float))
    print(" non-exact:", r["non_exact_passes"])
json.dump(rep, open(os.path.join(O, "stage3_checks", "repro_compare.json"), "w"), indent=1, default=float)
