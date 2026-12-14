"""Build the BLIND human G0 kit. Writes p0b_human_blind.csv (track_id, montage_path, true_end_reason) and a separate
p0b_human_key.csv that the rater must not open. Run after p0b_render3.py has produced p0b_img3/."""
import os, shutil, secrets
import numpy as np, pandas as pd
ROOT = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot"
pool = pd.read_csv(os.path.join(ROOT, "p0b_sample3_internal.csv"))
lab2 = pd.read_csv(os.path.join(ROOT, "p0b_labels2_model_rater.csv"))[["video", "pid", "true_end_reason"]].rename(columns={"true_end_reason": "model_rater_label"})
fresh = pool[pool.group == "fresh30_pie"].reset_index(drop=True)      # row order == p0b_img2 r000..r029
new = pool[pool.group != "fresh30_pie"].reset_index(drop=True)        # row order == p0b_img3 r000..r049
out = os.path.join(ROOT, "p0b_human_blind"); os.makedirs(out, exist_ok=True)
rng = np.random.RandomState(7); used = set(); rows = []
def tid():
    while True:
        t = "T" + secrets.token_hex(3).upper()
        if t not in used:
            used.add(t); return t
for i, r in fresh.iterrows():
    t = tid(); shutil.copy(os.path.join(ROOT, "p0b_img2", f"r{i:03d}.jpg"), os.path.join(out, t + ".jpg")); rows.append((t, r))
for i, r in new.iterrows():
    src = os.path.join(ROOT, "p0b_img3", f"r{i:03d}.jpg")
    assert os.path.exists(src), src
    t = tid(); shutil.copy(src, os.path.join(out, t + ".jpg")); rows.append((t, r))
order = rng.permutation(len(rows))
blind, key = [], []
for k in order:
    t, r = rows[k]
    blind.append(dict(track_id=t, montage_path=os.path.join("p0b_human_blind", t + ".jpg"), true_end_reason=""))
    key.append(dict(track_id=t, group=r.group, ds=r.ds, set=r.set, video=r.video, pid=r.pid, crossing=r.crossing, end_reason=r.end_reason, ego_end=r.ego_end))
pd.DataFrame(blind).to_csv(os.path.join(ROOT, "p0b_human_blind.csv"), index=False)
key = pd.DataFrame(key).merge(lab2, on=["video", "pid"], how="left")
key["rule_rep_pass"] = (key.end_reason == "border").astype(int)          # repaired rule applied to the track end
key.to_csv(os.path.join(ROOT, "p0b_human_key.csv"), index=False)
print("blind rows:", len(blind), "| key groups:", key.group.value_counts().to_dict())
