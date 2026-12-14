"""Data for the VIT-Ped reimplementation (features of the paper's "Data Preparation and Preprocessing").

Non-visual features per window (16 observed frames -> 15 after delta encoding):
  * bounding box (x1, y1, x2, y2) and centre (x, y): "delta encoding in which the bounding boxes and centers from the first frame are subtracted from the
    last n-1 frames and then ... the first frame [is] removed" -> 15 x 4 and 15 x 2. Coordinates are divided by the image size first (assumption; the paper
    only says delta encoding);
  * pose: 18 keypoints = 36 values per frame (paper: OpenPose keypoints of the PedestrianActionBenchmark repo). Here the 17 COCO ViTPose joints + neck
    (the same 18 joints), x/W and y/H, first frame dropped to align with the deltas (assumption: pose is not delta encoded, the paper does so for
    bbox and centre only);
  * ego speed: the 5 JAAD vehicle-action categories (stopped, slow, fast, decelerating, accelerating) as the numbers 0..4 (as the benchmark does).
Visual: local surround and global context from vitped.cache, 16 frames, divided by 255 (done in the training loop).
Splits: the official JAAD train / val / test windows of the PCPA protocol (same samples as the other models).
"""
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from pedgraph.fastdata import PoseData


def build_features(D):
    """-> dict block -> float32 [N, 15, k] for the rows of D (pooled train+val rows first, then test), see model.BLOCKS."""
    wh = D.wh.cpu().numpy()                                     # [N, 2]
    box = D.box.cpu().numpy() / np.concatenate([wh, wh], 1)[:, None, :]          # [N, 16, 4] in image-size units
    ctr = np.stack([(box[..., 0] + box[..., 2]) / 2, (box[..., 1] + box[..., 3]) / 2], -1)
    delta = lambda a: (a - a[:, :1])[:, 1:]
    kp = D.kp.cpu().numpy()[:, :, :18, :2] / wh[:, None, None, :]                # 17 COCO + neck
    return {
        'bbox': delta(box).astype(np.float32),
        'center': delta(ctr).astype(np.float32),
        'pose': kp.reshape(len(kp), kp.shape[1], 36)[:, 1:].astype(np.float32),
        'speed': D.veh.cpu().numpy()[:, 1:, None].astype(np.float32),
    }


class VitPedData:
    """Everything cached on the CPU: features, labels, window frame ids, and the paths of the image caches."""

    def __init__(self, samples_pkl, pose_cache, vis_cache):
        self.D = PoseData(samples_pkl, pose_cache, torch.device('cpu'), with_images=False)
        D = self.D
        self.feats = build_features(D)
        self.y = D.y_np
        self.frames = np.concatenate([D.pool_rec['frames'], D.test_rec['frames']])        # [N, 16]
        self.vid, self.pid = D.vid, D.pid
        self.n_train, self.n_pool, self.n_test = D.n_train, D.n_pool, D.n_test
        self.rows = {'train': np.arange(D.n_train), 'val': np.arange(D.n_train, D.n_pool), 'test': D.test_rows}
        self.vis_cache = vis_cache
        self.mm = {}                                            # (kind, vid) -> (array, index); filled lazily (memory-mapped) or by preload()

    def _open(self, kind, vid, load):
        key = (kind, vid)
        if key not in self.mm:
            base = os.path.join(self.vis_cache, f'{kind}_{vid}')
            arr = np.load(base + '.npy') if load else np.load(base + '.npy', mmap_mode='r')
            keys = json.load(open(base + '.json'))
            index = {(p, int(f)): i for i, (p, f) in enumerate(keys)} if kind == 's' else {int(f): i for i, f in enumerate(keys)}
            self.mm[key] = (arr, index)
        return self.mm[key]

    def preload(self, visual):
        """Load the image caches of all videos fully into RAM (do this before the DataLoader forks its workers, which then share the memory).
        The per-sample read is 1.2 MB of random access; from RAM an epoch is compute-bound instead of disk-bound."""
        for vid in sorted(set(map(str, self.vid))):
            if 'surround' in visual:
                self._open('s', vid, True)
            if 'global' in visual:
                self._open('g', vid, True)

    def class_weights(self, rows):
        y = self.y[rows]
        n1, n0 = y.sum(), len(y) - y.sum()
        return {1: len(y) / (2 * n1), 0: len(y) / (2 * n0)}               # inverse frequency ("balanced")


class VitPedDataset(Dataset):
    def __init__(self, data, rows, blocks, visual):
        self.d, self.rows, self.blocks, self.visual = data, np.asarray(rows), blocks, visual

    def __len__(self):
        return len(self.rows)

    def _load(self, kind, vid):
        return self.d._open(kind, vid, False)

    def __getitem__(self, k):
        i = int(self.rows[k])
        d = self.d
        out = {'nonvis': torch.from_numpy(np.concatenate([d.feats[b][i] for b in self.blocks], -1)),
               'y': torch.tensor(float(d.y[i])), 'idx': i}
        fr = [int(f) for f in d.frames[i]]
        vid, pid = str(d.vid[i]), str(d.pid[i])
        if 'surround' in self.visual:
            arr, ix = self._load('s', vid)
            out['surround'] = torch.from_numpy(np.ascontiguousarray(arr[[ix[(pid, f)] for f in fr]])).permute(0, 3, 1, 2)
        if 'global' in self.visual:
            arr, ix = self._load('g', vid)
            out['global'] = torch.from_numpy(np.ascontiguousarray(arr[[ix[f] for f in fr]])).permute(0, 3, 1, 2)
        return out
