"""PIEPredict intention model (convlstm_encdec, context_loc_pretrained/model.h5) re-implemented in torch.
Weights read from the Keras .h5 with h5py (HDF5 arrays only; no pickle, no TF).
Semantics follow Keras 2.2.1: ConvLSTM2D(valid input conv, 'same' recurrent conv, gates i,f,c,o, hard_sigmoid recurrent act,
tanh act), Flatten channels_last, RepeatVector(15), concat bbox, LSTM(128, gates i,f,c,o, hard_sigmoid/tanh), Dense(1, sigmoid).
Dropout is inactive at inference. Also provides an independent float64 numpy forward for cross-checking the port.
"""
import h5py, numpy as np, torch, torch.nn.functional as F

H5 = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot\ext_repos\PIEPredict\data\pie\intention\context_loc_pretrained\model.h5"


def load_weights(p=H5):
    f = h5py.File(p, "r")
    g = lambda a, b: f[f"model_weights/{a}/{a}/{b}:0"][()]
    return dict(ck=g("conv_lst_m2d_1", "kernel"), cr=g("conv_lst_m2d_1", "recurrent_kernel"), cb=g("conv_lst_m2d_1", "bias"),
                lk=g("decoder_network", "kernel"), lr=g("decoder_network", "recurrent_kernel"), lb=g("decoder_network", "bias"),
                dk=g("decoder_dense", "kernel"), db=g("decoder_dense", "bias"))


def hard_sigmoid(x):
    return torch.clamp(0.2 * x + 0.5, 0.0, 1.0)


class PIEPredictIntent(torch.nn.Module):
    def __init__(self, w=None, dtype=torch.float32):
        super().__init__()
        w = w or load_weights()
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dtype)
        self.register_buffer("ck", T(w["ck"].transpose(3, 2, 0, 1)))      # (256,512,2,2) OIHW
        self.register_buffer("cr", T(w["cr"].transpose(3, 2, 0, 1)))      # (256,64,2,2)
        for n in ["cb", "lk", "lr", "lb", "dk", "db"]:
            self.register_buffer(n, T(w[n]))

    @torch.no_grad()
    def forward(self, feat, bbox):
        """feat (B,15,7,7,512) channels-last features; bbox (B,15,4) raw pixel xtl,ytl,xbr,ybr. Returns probability (B,)."""
        B, T = feat.shape[:2]
        h = feat.new_zeros(B, 64, 6, 6); c = feat.new_zeros(B, 64, 6, 6)
        for t in range(T):
            x = feat[:, t].permute(0, 3, 1, 2)                              # (B,512,7,7)
            gx = F.conv2d(x, self.ck, self.cb)                               # valid -> (B,256,6,6)
            gh = F.conv2d(F.pad(h, (0, 1, 0, 1)), self.cr)                   # TF 'same' for k=2: pad end only
            z = gx + gh
            zi, zf, zc, zo = z.split(64, dim=1)
            i, f, o = hard_sigmoid(zi), hard_sigmoid(zf), hard_sigmoid(zo)
            c = f * c + i * torch.tanh(zc)
            h = o * torch.tanh(c)
        enc = h.permute(0, 2, 3, 1).reshape(B, -1)                           # channels-last flatten, 2304
        hl = feat.new_zeros(B, 128); cl = feat.new_zeros(B, 128)
        for t in range(T):
            x = torch.cat([enc, bbox[:, t]], dim=1)
            z = x @ self.lk + hl @ self.lr + self.lb
            zi, zf, zc, zo = z.split(128, dim=1)
            i, f, o = hard_sigmoid(zi), hard_sigmoid(zf), hard_sigmoid(zo)
            cl = f * cl + i * torch.tanh(zc)
            hl = o * torch.tanh(cl)
        return torch.sigmoid(hl @ self.dk + self.db).squeeze(1)


def numpy_reference(feat, bbox, w):
    """Independent, loop-explicit float64 numpy forward of the same model (no torch/F.conv2d), for cross-checking."""
    hs = lambda x: np.clip(0.2 * x + 0.5, 0, 1)
    sg = lambda x: 1 / (1 + np.exp(-x))
    feat = feat.astype(np.float64); bbox = bbox.astype(np.float64)
    ck, cr, cb = w["ck"].astype(np.float64), w["cr"].astype(np.float64), w["cb"].astype(np.float64)
    out = []
    for b in range(feat.shape[0]):
        h = np.zeros((6, 6, 64)); c = np.zeros((6, 6, 64))
        for t in range(feat.shape[1]):
            x = feat[b, t]                                                    # (7,7,512)
            hp = np.zeros((7, 7, 64)); hp[:6, :6] = h                         # same-pad at the end
            z = np.zeros((6, 6, 256))
            for dy in range(2):
                for dx in range(2):
                    z += x[dy:dy + 6, dx:dx + 6, :] @ ck[dy, dx] + hp[dy:dy + 6, dx:dx + 6, :] @ cr[dy, dx]
            z += cb
            i, f, g, o = z[..., :64], z[..., 64:128], z[..., 128:192], z[..., 192:]
            c = hs(f) * c + hs(i) * np.tanh(g); h = hs(o) * np.tanh(c)
        enc = h.reshape(-1)
        hl = np.zeros(128); cl = np.zeros(128)
        for t in range(feat.shape[1]):
            z = np.concatenate([enc, bbox[b, t]]) @ w["lk"].astype(np.float64) + hl @ w["lr"].astype(np.float64) + w["lb"].astype(np.float64)
            i, f, g, o = z[:128], z[128:256], z[256:384], z[384:]
            cl = hs(f) * cl + hs(i) * np.tanh(g); hl = hs(o) * np.tanh(cl)
        out.append(sg(hl @ w["dk"].astype(np.float64) + w["db"].astype(np.float64))[0])
    return np.array(out)
