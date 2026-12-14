class Grab:
    """InternVL read-only hooks. ENC: mlp1 output [16 frames, 256, d] -> mean over tokens -> mean over frame pairs [8, d].
    VIS(L): decoder layer L output at the IMG_CONTEXT positions, pooled the same way [8, d]. Q(L): output at the last position.
    Pooling in fp32, stored fp16."""

    def __init__(self, model):
        self.model, self.h, self.cur, self.want_vis = model, [], None, True

    def on(self, want_vis):
        m = self.model
        self.want_vis = want_vis
        self.cur = dict(Q={}, VIS={}, ENC=None, T=8, per=int(m.num_image_token), pos=None, thw=[16, int(m.num_image_token)],
                        vis_start=None, nf=16)
        self.h.append(m.mlp1.register_forward_hook(self._enc))
        for L in LAYERS:
            self.h.append(m.language_model.model.layers[L - 1].register_forward_hook(self._mk(L)))

    def off(self):
        for h in self.h:
            h.remove()
        self.h = []

    def _pool(self, x):                                             # [16, per, d] fp32 -> [8, d]
        return x.mean(1).view(8, 2, -1).mean(1)

    def _enc(self, m, a, out):
        x = out.float()
        assert x.shape[0] == 16 and x.shape[1] == self.cur["per"], x.shape
        self.cur["ENC"] = self._pool(x).half().cpu()

    def _pos(self):
        if self.cur["pos"] is None:
            ids = LAST["ids"]
            pos = (ids == self.model.img_context_token_id).nonzero().flatten()
            assert len(pos) == 16 * self.cur["per"], (len(pos), self.cur["per"])
            self.cur["pos"], self.cur["vis_start"] = pos, int(pos[0])
        return self.cur["pos"]

    def _mk(self, L):
        def f(m, a, out):
            h = (out[0] if isinstance(out, tuple) else out)[0]          # [S, d]
            self.cur["Q"][L] = h[-1].float().half().cpu()
            if self.want_vis:
                v = h[self._pos().to(h.device)].float()
                self.cur["VIS"][L] = self._pool(v.view(16, self.cur["per"], -1)).half().cpu()
        return f


