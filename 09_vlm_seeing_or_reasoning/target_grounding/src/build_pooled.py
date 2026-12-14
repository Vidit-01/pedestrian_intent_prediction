"""Pool the cached features once (CPU): train, val, standard test, and the PM cache (all peds present).
Writes cache/pooled_{train,val,test,pm_cache}.npz (not committed)."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tgcommon import *

for sp in ("train", "val", "test"):
    t = time.time(); peds = list(cues(sp).track_id)
    pool = load_pooled([os.path.join(P, "probe", "outputs", sp, "features")], peds)
    assert set(pool) == set(peds) and all({"person", "scene", "q"} <= set(v) for v in pool.values()), sp
    np.savez(os.path.join(CACHE, f"pooled_{sp}.npz"), peds=np.array(peds), person=stack(pool, peds, "person"),
             scene=stack(pool, peds, "scene"), q=stack(pool, peds, "q"))
    print(sp, len(peds), round(time.time() - t), "s", flush=True)
pool = load_pooled([os.path.join(PM, "kaggle_pass", "features")])
peds = sorted(pool)
assert all({"person", "scene", "q"} <= set(v) for v in pool.values())
np.savez(os.path.join(CACHE, "pooled_pm_cache.npz"), peds=np.array(peds), person=stack(pool, peds, "person"),
         scene=stack(pool, peds, "scene"), q=stack(pool, peds, "q"))
print("pm_cache", len(peds), flush=True)
