"""Score the PIEPredict intention model (torch port) on set03: (a) its own window protocol, (b) all set03 landmarks.
Own windows follow pie_data._get_intention + pie_intent.test_chunk: frames exp_start_point..critical_point of every pedestrian,
15-frame windows, stride 1 (overlap=1), label intention_binary = intention_prob > 0.5, input = VGG16 context features + raw bbox.
Landmark windows: last 15 frames of my 16-frame history ending at the landmark (index-based, like the rest of the pilot).
"""
import os, sys, pickle, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
import piepredict_port as P

ROOT = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot"
FE = os.path.join(ROOT, "data_pie", "feats"); OUT = os.path.join(ROOT, "work", "ext_preds"); os.makedirs(OUT, exist_ok=True)
tr = [t for t in pickle.load(open(os.path.join(ROOT, "work", "tracks.pkl"), "rb"))["pie"] if t["set"] == "set03"]
tracks = {f"{t['video']}_{t['pid']}": t for t in tr}


class Feats:
    def __init__(self):
        self.f, self.keys, self.order, self.code = {}, {}, {}, {}
        for v in sorted({t["video"] for t in tr}):
            fp = os.path.join(FE, v + "_feat.npy")
            if not os.path.exists(os.path.join(FE, v + "_pids.pkl")): continue   # written last by extract_vgg
            self.f[v] = np.load(fp, mmap_mode="r")
            idx = np.load(os.path.join(FE, v + "_idx.npy"))
            c2p = pickle.load(open(os.path.join(FE, v + "_pids.pkl"), "rb"))      # code -> pid (written by extract_vgg)
            self.code[v] = {p: c for c, p in c2p.items()}
            k = idx[:, 0].astype(np.int64) * 10_000_000 + idx[:, 1]
            o = np.argsort(k); self.keys[v] = k[o]; self.order[v] = o
        self.have = set(self.f)

    def get(self, video, pid, frames):
        k = self.code[video][pid] * 10_000_000 + np.asarray(frames, np.int64)
        pos = np.searchsorted(self.keys[video], k)
        assert (self.keys[video][pos] == k).all(), "missing feature rows"
        return np.asarray(self.f[video][self.order[video][pos]])


def batches(items, feats, bs=64):
    """items: list of (key, idx_array_of_15_track_positions). yields (feat tensor, bbox tensor, item slice)."""
    for s in range(0, len(items), bs):
        part = items[s:s + bs]; F, B = [], []
        for key, pos in part:
            t = tracks[key]; fr = t["frames"][pos]
            F.append(feats.get(t["video"], t["pid"], fr)); B.append(t["bbox"][pos].astype(np.float32))
        yield torch.from_numpy(np.stack(F)).float(), torch.from_numpy(np.stack(B)), s


def run(items, feats, model, dev):
    out = np.zeros(len(items), np.float32)
    for F, B, s in batches(items, feats):
        out[s:s + len(F)] = model(F.to(dev), B.to(dev)).cpu().numpy()
        if (s // 64) % 50 == 0: print(s, "/", len(items), flush=True)
    return out


if __name__ == "__main__":
    dev = "cpu"
    feats = Feats(); print("videos with features:", len(feats.have))
    model = P.PIEPredictIntent().to(dev).eval()
    # ---- own windows
    own = []
    for key, t in tracks.items():
        if t["video"] not in feats.have: continue
        fr = list(t["frames"])
        if t["exp_start"] not in fr or t["critical_point"] not in fr: continue
        a, b = fr.index(t["exp_start"]), fr.index(t["critical_point"])
        n = b - a + 1
        for i in range(0, n - 15 + 1, 1):
            own.append((key, np.arange(a + i, a + i + 15), int(t["intention"] > 0.5)))
    print("own windows", len(own))
    sc = run([(k, p) for k, p, _ in own], feats, model, dev)
    pd.DataFrame(dict(key=[o[0] for o in own], start=[int(o[1][0]) for o in own], y=[o[2] for o in own], score=sc)).to_parquet(os.path.join(OUT, "pp_own.parquet"))
    # ---- landmarks
    pp = pd.read_parquet(os.path.join(ROOT, "pp_pie.parquet")); pp = pp[(pp.split == "test") & pp.video.isin(feats.have)].copy()
    items = []
    for key, sf in zip(pp.key, pp.s_frame):
        fr = list(tracks[key]["frames"]); k = fr.index(int(sf))
        items.append((key, np.arange(k - 14, k + 1)))
    pp["score"] = run(items, feats, model, dev)
    pp.to_parquet(os.path.join(OUT, "pp_landmarks.parquet"))
    print("done", len(own), len(pp))
