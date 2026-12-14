"""Step 0.1: temporal resolution of PIE ego signals (run lengths of identical consecutive values)."""
import itertools, json, sys, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

FPS = 30
FIELDS = ["OBD_speed", "GPS_speed", "accX", "accY", "accZ"]
MOVING_KMH = 1.8      # 0.5 m/s, same threshold as the stationary stratum
out = Path(sys.argv[1]); zpath = Path(sys.argv[2])
z = zipfile.ZipFile(zpath)
runs = {f: {"all": [], "moving": []} for f in FIELDS}
per_video = []
for name in sorted(n for n in z.namelist() if n.endswith("_obd.xml")):
    fr = ET.fromstring(z.read(name)).findall("./frame")
    data = {f: np.array([float(x.get(f)) for x in fr]) for f in FIELDS}
    moving = data["OBD_speed"] >= MOVING_KMH
    row = {"video": name.split("/", 1)[1].replace("_obd.xml", ""), "n_frames": len(fr), "moving_share": moving.mean()}
    for f in FIELDS:
        v = data[f]
        lens = np.array([len(list(g)) for _, g in itertools.groupby(v)])
        ends = np.cumsum(lens) - 1
        mv = lens[moving[ends - lens + 1] & moving[ends]]     # runs entirely while moving (start and end frame)
        runs[f]["all"].extend(lens.tolist()); runs[f]["moving"].extend(mv.tolist())
        row[f"{f}_median_run_moving"] = float(np.median(mv)) if len(mv) else np.nan
        row[f"{f}_hz_moving"] = FPS * len(mv) / mv.sum() if len(mv) else np.nan
    per_video.append(row)
pv = pd.DataFrame(per_video); pv.to_csv(out / "obd_resolution_per_video.csv", index=False)

summ = {}
for f in FIELDS:
    for k in ("all", "moving"):
        a = np.array(runs[f][k])
        summ[f"{f}|{k}"] = {"n_runs": int(len(a)), "median_frames": float(np.median(a)),
                            "q25": float(np.quantile(a, .25)), "q75": float(np.quantile(a, .75)),
                            "mean_frames": float(a.mean()),
                            "effective_hz_pooled": float(FPS * len(a) / a.sum()),
                            "share_runs_ge_15_frames": float((a >= 15).mean())}
json.dump(summ, open(out / "obd_resolution_summary.json", "w"), indent=2)

fig, axes = plt.subplots(1, len(FIELDS), figsize=(4 * len(FIELDS), 3.4))
for ax, f in zip(axes, FIELDS):
    a = np.array(runs[f]["moving"])
    ax.hist(np.clip(a, 1, 60), bins=np.arange(1, 62), color="C0")
    ax.set_title(f"{f} (moving)\nmedian {np.median(a):.0f} fr, {FPS*len(a)/a.sum():.1f} Hz")
    ax.set_xlabel("run length of identical values (frames, clipped at 60)")
axes[0].set_ylabel("runs")
plt.tight_layout(); plt.savefig(out / "plots" / "obd_run_lengths.png", dpi=130)
print(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in summ.items()}, indent=1))
print(pv[[c for c in pv.columns if "hz" in c]].describe().round(2))
