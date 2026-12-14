# ==== mech_main.py : stages of the mechanistic pilot. STAGE (config cell) selects one of
# SMOKE (validation gate V1-V6 + timings), A (temporal extraction, train + val), B1 (text patching, val),
# B2 (visual patching, val), BT (frozen confirmation on test), C (steering). Nothing reads crossing labels on GPU.
CUES5 = ["walking", "looking", "crosswalk", "signal", "intersection"]
KEYS6 = ["cross"] + CUES5
ORD = ("YN", "NY")
L_EVEN = list(range(0, NL, 2))                    # 0, 2, ..., 36
L_TEMP = [0, 8, 16, 24]
L_CTRL = [0, 6, 12, 18, 24, 30, 36]
READ = [("cross", "YN"), ("cross", "NY"), ("walking", "YN"), ("walking", "NY")]
NGPU = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())


def T_(key, order):
    return TEXTS[f"{key}_{order}"]


def dump(obj, name):
    json.dump(obj, open(os.path.join(OUT, name), "w"), indent=1, default=float)


def mine(items, k):
    return [x for i, x in enumerate(items) if i % NGPU == k]


def nan_guard(E, fn):
    """Run fn(); if any score is NaN, rerun once with the vision tower in fp32 (frozen retry rule)."""
    res = fn()
    if not res.get("nan"):
        res["retry_fp32_vision"] = False
        return res
    try:
        E.model.visual.float()
        res = fn()
        res["retry_fp32_vision"] = True
    finally:
        E.model.visual.half()
    return res


# ================================================================== SMOKE: validation gate
def smoke_worker(k):
    E = Engine(k)
    load_split("val")
    peds = mine(META["smoke_val"], k)
    out = dict(V1=[], V2=[], V3=[], V4=None, V5=[], V6=[], timing={})
    tm = lambda: (torch.cuda.synchronize(E.dev), time.time())[1]
    for n, ped in enumerate(peds):
        fr, row = raw_frames("val", ped)
        rf = render_full(fr, row)
        pi = E.prepare(rf, row)
        # V1: frozen full pass vs split pass (pixel prefill), split with capture hooks, split with embeds prefill
        r = dict(ped=ped)
        for key, order in (("cross", "YN"), ("cross", "NY"), ("walking", "YN")):
            t0 = tm(); r[f"full_{key}_{order}"] = E.full_pass(rf, T_(key, order))[0]; r["t_full"] = tm() - t0
        t0 = tm(); cache = E.prefill(pi); r["t_prefill_pixel"] = tm() - t0
        for key, order in (("cross", "YN"), ("cross", "NY"), ("walking", "YN")):
            t0 = tm(); r[f"split_{key}_{order}"] = E.suffix(cache, pi["P"], T_(key, order))[0]; r["t_suffix"] = tm() - t0
        st = {}
        cache = E.prefill(pi, cfg={"cap": [Engine.cap_pool(pi, st)]})
        r["split_cap_cross_YN"] = E.suffix(cache, pi["P"], T_("cross", "YN"), cfg={"cap": [Engine.cap_last({})]})[0]
        t0 = tm(); emb = E.video_embeds(pi); r["t_embeds"] = tm() - t0
        t0 = tm(); cache = E.prefill(pi, embeds=emb.clone()); r["t_prefill_embeds"] = tm() - t0
        r["emb_cross_YN"] = E.suffix(cache, pi["P"], T_("cross", "YN"))[0]
        for o in ORD:
            r[f"cached_{o}"] = META["cached_val_c2"].get(f"{ped}|R0|C2|full|{o}")
        r["n_tok"] = int(pi["inp"]["input_ids"].shape[1]); r["P"] = pi["P"]; r["T"] = pi["T"]; r["hw"] = pi["hw"]
        r["counts"] = pi["counts"]; r["raw_counts"] = pi["raw_counts"]; r["info"] = pi["info"]
        out["V1"].append(r)
        say(f"[gpu{k}] V1 {ped}: full {r['full_cross_YN']:.4f} split {r['split_cross_YN']:.4f} cap {r['split_cap_cross_YN']:.4f} "
            f"emb {r['emb_cross_YN']:.4f} cached {r['cached_YN']}")
        if n < 2:
            # V2: temporal mapping. Gray out frames 6, 7 (group 3) -> layer-0 change must be confined to group 3.
            fr2 = [f.copy() for f in fr]
            for f in (6, 7):
                fr2[f][:] = 128
            pi2 = E.prepare(render_full(fr2, row), row)
            e2 = E.video_embeds(pi2)
            d = (e2 - emb)[0, pi["v0"]:pi["v0"] + len(pi["pos"])].float().abs().amax(-1).view(pi["T"], pi["hw"])
            # also: frame 6 only
            fr3 = [f.copy() for f in fr]; fr3[6][:] = 128
            e3 = E.video_embeds(E.prepare(render_full(fr3, row), row))
            d3 = (e3 - emb)[0, pi["v0"]:pi["v0"] + len(pi["pos"])].float().abs().amax(-1).view(pi["T"], pi["hw"])
            out["V2"].append(dict(ped=ped, max_by_group_f67=d.amax(1).tolist(), max_by_group_f6=d3.amax(1).tolist()))
            # V3: spatial leakage at layer 0 and deeper: fill the expanded box with the ring mean (pedmask render)
            pm = render(fr, row, "pedmask", WIDTH)
            pi3 = E.prepare(pm, row)
            st3 = {}
            E.prefill(pi3, cfg={"cap": [Engine.cap_pool(pi3, st3)]})
            e4 = E.video_embeds(pi3)
            dd = (e4 - emb)[0, pi["v0"]:pi["v0"] + len(pi["pos"])].float().abs().amax(-1)
            pa, sa = pi["person_all"], pi["scene_all"]
            rel = {}
            for ell in (0, 1, 4, 9, 18, 27, 36):
                a, b = st[ell].float().view(pi["T"], 2, -1), st3[ell].float().view(pi["T"], 2, -1)
                rel[ell] = dict(person=float(((a[:, 0] - b[:, 0]).norm(dim=-1) / a[:, 0].norm(dim=-1)).mean()),
                                scene=float(((a[:, 1] - b[:, 1]).norm(dim=-1) / a[:, 1].norm(dim=-1)).mean()))
            out["V3"].append(dict(ped=ped, l0_person_maxabs_mean=float(dd[pa].mean()), l0_scene_maxabs_mean=float(dd[sa].mean()),
                                  l0_scene_frac_changed=float((dd[sa] > 1e-3).float().mean()), pooled_rel_change=rel))
            # V5: B1 sanity on this track (walking sentence): complete patch -> clean; pre-cue patch -> corrupted
            cache = E.prefill(pi)
            pres, absn = META["b1_sent"]["walking"]
            tc, tx = with_sentence(T_("cross", "YN"), pres), with_sentence(T_("cross", "YN"), absn)
            ic, ix = E.suffix_ids(tc)[1], E.suffix_ids(tx)[1]
            Cc, Cx = {}, {}
            sc_ = E.suffix(cache, pi["P"], ids=ic, cfg={"cap": [Engine.cap_all(Cc)]})[0]
            sx_ = E.suffix(cache, pi["P"], ids=ix, cfg={"cap": [Engine.cap_all(Cx)]})[0]
            allidx = torch.arange(len(ix), device=E.dev)
            word = (ic != ix).nonzero().flatten()
            t0 = tm()
            s_all = E.suffix(cache, pi["P"], ids=ix, cfg={"patch": {18: (allidx, Cc[18])}})[0]
            t_patch_sfx = tm() - t0
            s_pre = E.suffix(cache, pi["P"], ids=ix, cfg={"patch": {18: (word - 1, Cc[18][word - 1])}})[0]
            s_fin36 = E.suffix(cache, pi["P"], ids=ix, cfg={"patch": {36: (allidx[-1:], Cc[36][-1:])}})[0]
            out["V5"].append(dict(ped=ped, s_clean=sc_, s_corr=sx_, s_complete18=s_all, s_pre18=s_pre, s_final36=s_fin36,
                                  n_word=len(word), S=len(ix), t_patch_suffix=t_patch_sfx))
            # V6: B2 sanity: complete video+vision_end patch clean -> corrupted at l=18 gives clean; sham gives corrupted
            pair = META["b2_val"][k * 2 + n] if len(META["b2_val"]) > k * 2 + n else None
            if pair is not None:
                load_split(pair["split"])
                fr_r, row_r = raw_frames(pair["split"], pair["rec"])
                fr_d, row_d = raw_frames(pair["split"], pair["don"])
                vc = render_full(paste_person(fr_r, row_r, fr_d, row_d, "self")[0], row_r)
                vx = render_full(paste_person(fr_r, row_r, fr_d, row_d, "donor")[0], row_r)
                pc, px = E.prepare(vc, row_r), E.prepare(vx, row_r)
                assert torch.equal(pc["pos"], px["pos"])
                ec, ex = E.video_embeds(pc), E.video_embeds(px)
                Sc, Sx = {}, {}
                v0, P = pc["v0"], pc["P"]
                span = lambda store: (lambda ell, h: store.__setitem__(ell, h[0, v0:P].clone()))
                cc = E.prefill(pc, embeds=ec.clone(), cfg={"cap": [span(Sc)]})
                s_c = E.suffix(cc, P, T_("walking", "YN"))[0]
                cx = E.prefill(px, embeds=ex.clone(), cfg={"cap": [span(Sx)]})
                s_x = E.suffix(cx, P, T_("walking", "YN"))[0]
                idx_all = torch.arange(v0, P, device=E.dev)
                t0 = tm()
                cp = E.prefill(px, embeds=ex.clone(), cfg={"patch": {18: (idx_all, Sc[18])}})
                t_patch_prefill = tm() - t0
                s_cp = E.suffix(cp, P, T_("walking", "YN"))[0]
                pidx = v0 + pc["person_all"]
                csh = E.prefill(px, embeds=ex.clone(), cfg={"patch": {18: (pidx, Sx[18][pc["person_all"]])}})
                s_sh = E.suffix(csh, P, T_("walking", "YN"))[0]
                cpp = E.prefill(px, embeds=ex.clone(), cfg={"patch": {0: (pidx, Sc[0][pc["person_all"]])}})
                s_pp0 = E.suffix(cpp, P, T_("walking", "YN"))[0]
                out["V6"].append(dict(pair=pair, s_clean=s_c, s_corr=s_x, s_complete18=s_cp, s_sham18=s_sh,
                                      s_person0=s_pp0, t_patch_prefill=t_patch_prefill,
                                      mem_gb=torch.cuda.max_memory_allocated(E.dev) / 1e9))
                say(f"[gpu{k}] V6 walking s clean {s_c:.3f} corr {s_x:.3f} complete18 {s_cp:.3f} sham {s_sh:.3f} person@0 {s_pp0:.3f}")
                del Sc, Sx
                torch.cuda.empty_cache()
    # V4 determinism: first track, 3 repeats of prefill + suffix with capture
    ped = peds[0]
    fr, row = raw_frames("val", ped)
    rf = render_full(fr, row)
    pi = E.prepare(rf, row)
    reps = []
    for _ in range(3):
        st = {}
        c = E.prefill(pi, cfg={"cap": [Engine.cap_pool(pi, st)]})
        s = E.suffix(c, pi["P"], T_("cross", "YN"))[0]
        reps.append((s, torch.stack([st[l] for l in range(NL)]).float().cpu()))
    out["V4"] = dict(ped=ped, s=[r[0] for r in reps], max_feat_diff=float(max((reps[i][1] - reps[0][1]).abs().max() for i in (1, 2))))
    out["mem_gb"] = torch.cuda.max_memory_allocated(E.dev) / 1e9
    dump(out, f"smoke_g{k}.json")
    say(f"[gpu{k}] smoke done")


def smoke_gate():
    res = [json.load(open(os.path.join(OUT, f"smoke_g{k}.json"))) for k in range(NGPU)]
    V1 = sum((r["V1"] for r in res), [])
    d_split = max(abs(v[f"split_{a}"] - v[f"full_{a}"]) for v in V1 for a in ("cross_YN", "cross_NY", "walking_YN"))
    d_cap = max(abs(v["split_cap_cross_YN"] - v["split_cross_YN"]) for v in V1)
    d_emb = max(abs(v["emb_cross_YN"] - v["split_cross_YN"]) for v in V1)
    d_cached = max(abs(v[f"full_cross_{o}"] - v[f"cached_{o}"]) for v in V1 for o in ORD if v[f"cached_{o}"] is not None)
    V2 = sum((r["V2"] for r in res), [])
    off = max(max(x for t, x in enumerate(v["max_by_group_f67"]) if t != 3) for v in V2)
    on = min(v["max_by_group_f67"][3] for v in V2)
    off6 = max(max(x for t, x in enumerate(v["max_by_group_f6"]) if t != 3) for v in V2)
    V5 = sum((r["V5"] for r in res), [])
    V6 = sum((r["V6"] for r in res), [])
    g = dict(d_split_vs_full=d_split, d_hooks=d_cap, d_embeds=d_emb, d_full_vs_frozen_cached=d_cached,
             temporal_offgroup_max=off, temporal_ongroup_min=on, temporal_offgroup_max_f6=off6,
             b1_complete_err=max(abs(v["s_complete18"] - v["s_clean"]) for v in V5),
             b1_pre_err=max(abs(v["s_pre18"] - v["s_corr"]) for v in V5),
             b1_final36_err=max(abs(v["s_final36"] - v["s_clean"]) for v in V5),
             b2_complete_err=max([abs(v["s_complete18"] - v["s_clean"]) for v in V6], default=None),
             b2_sham_err=max([abs(v["s_sham18"] - v["s_corr"]) for v in V6], default=None),
             det_spread=max(max(r["V4"]["s"]) - min(r["V4"]["s"]) for r in res),
             det_feat=max(r["V4"]["max_feat_diff"] for r in res))
    tol = 0.02
    g["checks"] = dict(split_equals_full=d_split <= tol, hooks_neutral=d_cap <= 1e-6, embeds_equal=d_emb <= tol,
                       full_matches_frozen=d_cached <= tol, temporal_confined=off <= 1e-6 and on > 0 and off6 <= 1e-6,
                       b1_patch_identity=g["b1_complete_err"] <= tol and g["b1_pre_err"] <= 1e-6 and g["b1_final36_err"] <= tol,
                       b2_patch_identity=(g["b2_complete_err"] is not None and g["b2_complete_err"] <= tol
                                          and g["b2_sham_err"] <= 1e-6))
    g["PASS"] = all(g["checks"].values())
    dump(g, "gate.json")
    say("GATE", json.dumps(g, indent=1, default=float))
    return g["PASS"]


# ================================================================== A: temporal extraction (train + val)
def a_worker(k):
    E = Engine(k)
    items = []
    for split in ("train", "val"):
        load_split(split)
        items += [(split, p) for p in sorted(ROWS[split])]
    if A_ONLY:
        items = [it for it in items if it[1] in set(A_ONLY)]
    my = mine(items, k)
    buf, shard, t_start, recs = [], 0, time.time(), []
    fh = open(os.path.join(OUT, f"a_scores_g{k}.jsonl"), "w")

    def flush():
        nonlocal buf, shard
        if not buf:
            return
        np.savez(os.path.join(OUT, f"A_g{k}_{shard:03d}.npz"), keys=np.array([b[0] for b in buf]),
                 V=np.stack([b[1] for b in buf]), L=np.stack([b[2] for b in buf]), cnt=np.stack([b[3] for b in buf]))
        shard += 1
        buf = []

    for n, (split, ped) in enumerate(my):
        if (time.time() - T0) / 3600 > MAX_H:
            say(f"[gpu{k}] time guard at {n}/{len(my)}"); break
        fr, row = raw_frames(split, ped)
        rf = render_full(fr, row)
        pi = E.prepare(rf, row)

        def one():
            st, lasts, sc, nan = {}, {}, {}, False
            cache = E.prefill(pi, cfg={"cap": [Engine.cap_pool(pi, st)]})
            for key in KEYS6:
                for o in ORD:
                    ls = {}
                    s, nn = E.suffix(cache, pi["P"], T_(key, o), cfg={"cap": [Engine.cap_last(ls)]} if o == "YN" else None)
                    sc[f"{key}_{o}"] = s
                    nan |= nn
                    if o == "YN":
                        lasts[key] = torch.stack([ls[l] for l in range(NL)]).half().cpu().numpy()
            V = torch.stack([st[l] for l in range(NL)]).cpu().numpy().reshape(NL, pi["T"], 2, -1)
            return dict(V=V, L=np.stack([lasts[k_] for k_ in KEYS6]), s=sc, nan=nan)
        res = nan_guard(E, one)
        nonfin = int((~np.isfinite(res["V"].astype(np.float32))).sum() + (~np.isfinite(res["L"].astype(np.float32))).sum())
        rec = dict(split=split, ped=ped, **res["s"], nan=res["nan"], retry=res["retry_fp32_vision"], nonfinite=nonfin,
                   counts=pi["counts"], raw_counts=pi["raw_counts"], T=pi["T"], hw=pi["hw"], P=pi["P"])
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        recs.append(rec)
        buf.append((f"{split}|{ped}", res["V"], res["L"], np.array(pi["counts"])))
        if len(buf) >= 100:
            flush()
        if n % 50 == 0:
            say(f"[gpu{k}] A {n + 1}/{len(my)} {(time.time() - t_start) / 60:.1f} min")
    flush()
    fh.close()
    # determinism: re-extract the first 3 items and compare
    det = []
    for split, ped in my[:3]:
        fr, row = raw_frames(split, ped)
        pi = E.prepare(render_full(fr, row), row)
        st = {}
        cache = E.prefill(pi, cfg={"cap": [Engine.cap_pool(pi, st)]})
        s = E.suffix(cache, pi["P"], T_("cross", "YN"))[0]
        z = np.load(os.path.join(OUT, f"A_g{k}_000.npz"))
        i = list(z["keys"]).index(f"{split}|{ped}")
        V = torch.stack([st[l] for l in range(NL)]).cpu().numpy().reshape(NL, pi["T"], 2, -1)
        r0 = next(r for r in recs if r["ped"] == ped and r["split"] == split)
        det.append(dict(ped=ped, ds=abs(s - r0["cross_YN"]), dV=float(np.abs(V.astype(np.float32) - z["V"][i].astype(np.float32)).max())))
    dump(det, f"a_det_g{k}.json")
    say(f"[gpu{k}] A done")


# ================================================================== B1: textual cue corruption (video + one cue sentence)
def spans(base, clean, corr):
    """LCP / LCS against the no-sentence suffix -> sentence span [a, b); word = positions where clean != corr."""
    a = 0
    while a < min(len(base), len(clean)) and base[a] == clean[a]:
        a += 1
    e = 0
    while e < min(len(base), len(clean)) - a and base[-1 - e] == clean[-1 - e]:
        e += 1
    b = len(clean) - e
    word = (clean != corr).nonzero().flatten()
    assert len(clean) == len(corr) and len(word) >= 1 and a <= int(word[0]) and int(word[-1]) < b, (a, b, word)
    return a, b, word


def b1_worker(k):
    E = Engine(k)
    split = B1_SPLIT
    load_split(split)
    tracks = mine(META[f"b1_{split}"], k)
    sites = META.get("frozen_b1_sites") if split == "test" else None
    fh = open(os.path.join(OUT, f"b1_g{k}.jsonl"), "w")
    prev = {}
    for n, ped in enumerate(tracks):
        fr, row = raw_frames(split, ped)
        pi = E.prepare(render_full(fr, row), row)
        P = pi["P"]
        cache = E.prefill(pi)
        for cue in CUES5:
            pres, absn = META["b1_sent"][cue]
            for o in ORD:
                base = E.suffix_ids(T_("cross", o))[1]
                ic = E.suffix_ids(with_sentence(T_("cross", o), pres))[1]
                ix = E.suffix_ids(with_sentence(T_("cross", o), absn))[1]
                a, b, word = spans(base, ic, ix)
                S = len(ix)
                G = dict(word=word, sent=torch.arange(a, b, device=E.dev), post=torch.arange(b, S - 1, device=E.dev),
                         final=torch.tensor([S - 1], device=E.dev))
                Cc, Cx = {}, {}
                s_c, n1 = E.suffix(cache, P, ids=ic, cfg={"cap": [Engine.cap_all(Cc)]})
                s_x, n2 = E.suffix(cache, P, ids=ix, cfg={"cap": [Engine.cap_all(Cx)]})
                rec = dict(ped=ped, cue=cue, order=o, s_clean=s_c, s_corr=s_x, nan=n1 or n2, S=S, a=a, b=b,
                           word=word.tolist(), patch={})
                todo = []
                if sites is None:
                    for ell in L_EVEN:
                        for g in ("word", "sent", "post", "final"):
                            todo.append((f"{g}@{ell}", ell, G[g], Cc))
                    for ell in (0, 18):
                        todo.append((f"pre@{ell}", ell, G["word"][:1] - 1, Cc))          # identical states: null check
                        todo.append((f"sham@{ell}", ell, G["word"], Cx))                  # corrupted -> corrupted
                    todo.append(("complete@18", 18, torch.arange(S, device=E.dev), Cc))
                    if (cue, o) in prev:
                        for ell in L_EVEN:
                            for g in ("word", "final"):
                                todo.append((f"rdonor_{g}@{ell}", ell, G[g], prev[(cue, o)]))
                else:
                    for st in sites:
                        g, ell = st.split("@"); ell = int(ell)
                        todo.append((st, ell, G[g], Cc))
                        if (cue, o) in prev:
                            todo.append((f"rdonor_{st}", ell, G[g], prev[(cue, o)]))
                        todo.append((f"sham_{st}", ell, G[g], Cx))
                for name, ell, idx, src in todo:
                    rec["patch"][name] = E.suffix(cache, P, ids=ix, cfg={"patch": {ell: (idx, src[ell][idx])}})[0]
                prev[(cue, o)] = Cc
                fh.write(json.dumps(rec) + "\n"); fh.flush()
        say(f"[gpu{k}] B1 {n + 1}/{len(tracks)} {ped} {(time.time() - T0) / 60:.1f} min")
    fh.close()


# ================================================================== B2: visual cue corruption (same-clip donor paste)
def b2_worker(k):
    E = Engine(k)
    pairs = mine(META[f"b2_{B2_SPLIT}"], k)
    sites = META.get("frozen_b2_sites") if B2_SPLIT == "test" else None
    fh = open(os.path.join(OUT, f"b2_g{k}.jsonl"), "w")
    pooled = {}
    for n, pr in enumerate(pairs):
        split = pr["split"]
        load_split(split)
        fr_r, row_r = raw_frames(split, pr["rec"])
        fr_d, row_d = raw_frames(split, pr["don"])
        fr_c, row_c = raw_frames(split, pr["ctrl"])
        vids = dict(orig=(fr_r, 0), clean=paste_person(fr_r, row_r, fr_d, row_d, "self"),
                    corr=paste_person(fr_r, row_r, fr_d, row_d, "donor"), ctrl=paste_person(fr_r, row_r, fr_c, row_c, "donor"))
        PI = {v: E.prepare(render_full(f, row_r), row_r) for v, (f, _) in vids.items()}
        for v in PI:
            assert torch.equal(PI[v]["pos"], PI["orig"]["pos"]) and PI[v]["P"] == PI["orig"]["P"]
        pi = PI["orig"]
        v0, P = pi["v0"], pi["P"]
        EM = {v: E.video_embeds(PI[v]) for v in ("clean", "corr", "ctrl")}
        span = lambda store: (lambda ell, h: store.__setitem__(ell, h[0, v0:P].clone()))
        ST, PO, LAST, CACHE = {}, {}, {}, {}
        rec = dict(pair=pr, skipped={v: s for v, (_, s) in vids.items()}, base={}, patch={}, nan=False)

        def readouts(cache, cap=False, tag=None):
            out = []
            for key, o in READ:
                ls = {}
                s, nn = E.suffix(cache, P, T_(key, o), cfg={"cap": [Engine.cap_last(ls)]} if cap else None)
                rec["nan"] |= nn
                out.append(s)
                if cap:
                    LAST[(tag, key, o)] = ls
            return out
        for v in ("orig", "clean", "corr", "ctrl"):
            st, po = {}, {}
            caps = [Engine.cap_pool(pi, po)] + ([span(st)] if v != "orig" else [])
            c = E.prefill(PI[v], embeds=None if v == "orig" else EM[v].clone(), cfg={"cap": caps})
            rec["base"][v] = readouts(c, cap=(v == "clean"), tag=v)
            if v != "orig":
                ST[v] = st
            PO[v] = torch.stack([po[l] for l in range(NL)]).float()       # [NL, 2T, d]
            if v == "corr":
                CACHE["corr"] = c
        # pooled person/scene (over groups, cell-count weighted) per variant, for probe read-out later
        cnt = torch.tensor(pi["counts"], device=E.dev, dtype=torch.float32)  # [T, 2] cells (person, scene)
        pv = {}
        for v in PO:
            x = PO[v].view(NL, pi["T"], 2, -1)
            wp = (cnt[:, 0] / cnt[:, 0].sum()).view(1, -1, 1)
            ws = (cnt[:, 1] / cnt[:, 1].sum()).view(1, -1, 1)
            pv[v] = torch.stack([(x[:, :, 0] * wp).sum(1), (x[:, :, 1] * ws).sum(1)], 1).half().cpu().numpy()   # [NL, 2, d]
            rec.setdefault("rel_change_vs_clean", {})
        for v in ("corr", "ctrl", "orig"):
            a_, b_ = PO["clean"].view(NL, pi["T"], 2, -1), PO[v].view(NL, pi["T"], 2, -1)
            rel = ((a_ - b_).norm(dim=-1) / a_.norm(dim=-1)).mean(1)            # [NL, 2]
            rec["rel_change_vs_clean"][v] = rel.cpu().numpy().round(5).tolist()
        pooled[f"{pr['rec']}|{pr['don']}"] = pv
        # ---- patch list
        pa, sa = pi["person_all"], pi["scene_all"]
        g = torch.Generator().manual_seed(1000 + pr["idx"])
        rl = torch.cat([pi["gs"][t][torch.randperm(len(pi["gs"][t]), generator=g)[:len(pi["gp"][t])].to(E.dev)]
                        for t in range(pi["T"])])
        todo = []
        if sites is None:
            for ell in L_EVEN:
                todo += [(f"person@{ell}", ell, pa, "clean"), (f"scene@{ell}", ell, sa, "clean")]
            for ell in L_TEMP:
                for t in range(pi["T"]):
                    todo.append((f"person_t{t}@{ell}", ell, pi["gp"][t], "clean"))
            for ell in L_CTRL:
                todo += [(f"randloc@{ell}", ell, rl, "clean"), (f"rdonor_person@{ell}", ell, pa, "ctrl")]
            todo += [("sham_person@0", 0, pa, "corr"), ("sham_person@18", 18, pa, "corr"),
                     ("complete@0", 0, None, "clean"), ("complete@18", 18, None, "clean")]     # MP-01: @0 is the identity gate
        else:
            for st_ in sites:
                gname, ell = st_.split("@"); ell = int(ell)
                if gname == "final":
                    continue
                idx = pa if gname == "person" else sa if gname == "scene" else pi["gp"][int(gname.split("_t")[1])]
                todo += [(st_, ell, idx, "clean"), (f"randloc_{st_}", ell, rl if gname != "scene" else pa, "clean"),
                         (f"rdonor_{st_}", ell, idx, "ctrl"), (f"sham_{st_}", ell, idx, "corr")]
            todo.append(("complete@0", 0, None, "clean"))
        for name, ell, idx, src in todo:
            if idx is None:
                seq, vals = torch.arange(v0, P, device=E.dev), ST[src][ell]
            else:
                seq, vals = v0 + idx, ST[src][ell][idx]
            c = E.prefill(PI["corr"], embeds=EM["corr"].clone(), cfg={"patch": {ell: (seq, vals)}})
            rec["patch"][name] = readouts(c)
        # final-position patches (suffix only, on the corrupted cache)
        fl = list(range(NL)) if sites is None else [int(s.split("@")[1]) for s in sites if s.startswith("final@")]
        for ell in fl:
            out = []
            for key, o in READ:
                S = len(E.suffix_ids(T_(key, o))[1])
                vals = LAST[("clean", key, o)][ell][None]
                out.append(E.suffix(CACHE["corr"], P, T_(key, o),
                                    cfg={"patch": {ell: (torch.tensor([S - 1], device=E.dev), vals)}})[0])
            rec["patch"][f"final@{ell}"] = out
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        del ST, CACHE, EM
        torch.cuda.empty_cache()
        say(f"[gpu{k}] B2 {n + 1}/{len(pairs)} {pr['rec']}<-{pr['don']} base {np.round(rec['base']['clean'], 2).tolist()} / "
            f"{np.round(rec['base']['corr'], 2).tolist()} {(time.time() - T0) / 60:.1f} min")
    np.savez(os.path.join(OUT, f"b2_pooled_g{k}.npz"), keys=np.array(list(pooled)),
             X=np.stack([np.stack([pooled[kk][v] for v in ("orig", "clean", "corr", "ctrl")]) for kk in pooled]))
    fh.close()


# ================================================================== C: steering (conditional; section 8)
C_ALPHAS = [0.25, 0.5, 1.0, 2.0]
C_READ_VAL = [("walking", "YN"), ("walking", "NY"), ("cross", "YN"), ("cross", "NY")]
C_READ_TEST = [(c, o) for c in ("walking", "cross", "crosswalk", "signal", "intersection") for o in ORD]


def c_worker(k):
    """META['c'] = {site: 'person@l' | 'scene@l' | 'final@l', dirs: {md: [d], lr: [d]}} (train-only directions from A).
    r_bar from 10 train tracks; alpha* chosen on 60 val tracks by the frozen rule (no labels); 80 test tracks at alpha*.
    Track lists are drawn from sorted track ids with fixed seeds (no labels)."""
    import random
    E = Engine(k)
    cs = META["c"]
    g, ell = cs["site"].split("@"); ell = int(ell)
    D = {n: torch.tensor(v, dtype=torch.float32) for n, v in cs["dirs"].items()}
    for sd in range(3):
        D[f"rand{sd}"] = torch.randn(len(D["md"]), generator=torch.Generator().manual_seed(sd))
    D = {n: (v / v.norm()).to(E.dev) for n, v in D.items()}
    for sp in ("train", "val", "test"):
        load_split(sp)
    pick = lambda sp, n, seed: sorted(random.Random(seed).sample(sorted(ROWS[sp]), n))
    tr10, va60, te80 = pick("train", 10, 9), pick("val", 60, 7), pick("test", 80, 8)

    def setup(sp, ped):
        fr, row = raw_frames(sp, ped)
        pi = E.prepare(render_full(fr, row), row)
        idx = None if g == "final" else pi["v0"] + (pi["person_all"] if g == "person" else pi["scene_all"])
        return pi, E.video_embeds(pi), idx

    # r_bar: mean token norm of the site group at layer ell (final: last position of the crossing prompt)
    norms = []
    for ped in tr10:
        pi, EM, idx = setup("train", ped)
        st = {}
        if g == "final":
            c = E.prefill(pi, embeds=EM.clone())
            E.suffix(c, pi["P"], T_("cross", "YN"), cfg={"cap": [Engine.cap_last(st)]})
            norms.append(float(st[ell].float().norm()))
        else:
            E.prefill(pi, embeds=EM.clone(), cfg={"cap": [lambda l, h: st.__setitem__(l, float(h[0, idx].float().norm(dim=-1).mean()))
                                                          if l == ell else None]})
            norms.append(st[ell])
    rbar = float(np.mean(norms))
    say(f"[gpu{k}] C site {cs['site']} r_bar {rbar:.2f}")

    def scores(pi, EM, idx, vec, reads):
        P = pi["P"]
        if g == "final":
            c = E.prefill(pi, embeds=EM.clone())
            out = []
            for key, o in reads:
                S = len(E.suffix_ids(T_(key, o))[1])
                cfg = None if vec is None else {"add": {ell: (torch.tensor([S - 1], device=E.dev), vec)}}
                out.append(E.suffix(c, P, T_(key, o), cfg=cfg)[0])
            return out
        c = E.prefill(pi, embeds=EM.clone(), cfg=None if vec is None else {"add": {ell: (idx, vec)}})
        return [E.suffix(c, P, T_(key, o))[0] for key, o in reads]

    # ---- val: alpha selection (skipped when C_ALPHA_FIXED is set: re-run at an alpha already chosen on val, MP-05)
    if C_ALPHA_FIXED is not None:
        astar = float(C_ALPHA_FIXED)
        if k == 0:
            dump(dict(alpha_star=astar, r_bar=rbar, fixed=True, note="alpha* recomputed offline on val (finite tracks), MP-05"), "c_alpha.json")
        say(f"[gpu{k}] C alpha* fixed = {astar}")
    else:
        astar = c_select_alpha(k, va60, setup, scores, D, rbar)
        if astar is None:
            return
    c_test(k, te80, setup, scores, D, rbar, astar)


def c_select_alpha(k, va60, setup, scores, D, rbar):
    fh = open(os.path.join(OUT, f"c_val_g{k}.jsonl"), "w")
    for n, ped in enumerate(mine(va60, k)):
        pi, EM, idx = setup("val", ped)
        rec = dict(ped=ped, base=scores(pi, EM, idx, None, C_READ_VAL), steer={})
        for u in ("md", "lr"):
            for a in C_ALPHAS:
                for sg in (1, -1):
                    rec["steer"][f"{u}|{sg * a}"] = scores(pi, EM, idx, sg * a * rbar * D[u], C_READ_VAL)
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        say(f"[gpu{k}] C val {n + 1} {(time.time() - T0) / 60:.1f} min")
    fh.close()
    open(os.path.join(OUT, f"c_val_done_g{k}"), "w").close()
    tw = time.time()
    while len(glob.glob(os.path.join(OUT, "c_val_done_g*"))) < NGPU:
        if time.time() - tw > 1800:
            say(f"[gpu{k}] C: other worker did not finish val within 30 min; stopping"); return None
        time.sleep(5)
    V = [json.loads(l) for p in sorted(glob.glob(os.path.join(OUT, "c_val_g*.jsonl"))) for l in open(p)]
    V = [r for r in V if np.all(np.isfinite(r["base"])) and all(np.all(np.isfinite(v)) for v in r["steer"].values())]  # MP-05
    walk = lambda x: (x[0] + x[1]) / 2
    astar, shifts = 2.0, {}
    for a in C_ALPHAS:
        for u in ("md", "lr"):
            sh = np.mean([((walk(r["steer"][f"{u}|{a}"]) - walk(r["base"])) + (walk(r["base"]) - walk(r["steer"][f"{u}|{-a}"]))) / 2 for r in V])
            shifts[f"{u}|{a}"] = float(sh)
        if max(shifts[f"md|{a}"], shifts[f"lr|{a}"]) >= 0.5:
            astar = a
            break
    if k == 0:
        dump(dict(alpha_star=astar, r_bar=rbar, val_mean_intended_shift=shifts, n_val=len(V)), "c_alpha.json")
    say(f"[gpu{k}] C alpha* = {astar} shifts {shifts}")
    return astar


def c_test(k, te80, setup, scores, D, rbar, astar):
    fh = open(os.path.join(OUT, f"c_test_g{k}.jsonl"), "w")
    for n, ped in enumerate(mine(te80, k)):
        pi, EM, idx = setup("test", ped)
        rec = dict(ped=ped, alpha=astar, reads=[f"{a}_{b}" for a, b in C_READ_TEST], base=scores(pi, EM, idx, None, C_READ_TEST), steer={})
        for u in D:
            for sg in (1, -1):
                rec["steer"][f"{u}|{sg}"] = scores(pi, EM, idx, sg * astar * rbar * D[u], C_READ_TEST)
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        say(f"[gpu{k}] C test {n + 1} {(time.time() - T0) / 60:.1f} min")
    fh.close()


# ================================================================== driver
if __name__ == "__main__":
    say("torch", torch.__version__, subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID, revision=MODEL_REV)
    import transformers
    say("transformers", transformers.__version__, "| stage", STAGE, "| gpus", NGPU)
    W = dict(SMOKE=smoke_worker, A=a_worker, B1=b1_worker, B2=b2_worker, C=c_worker)
    stages = STAGE.split("+")
    for stg in stages:
        t0 = time.time()
        codes = run_workers(W[stg], NGPU)
        say(f"stage {stg} wall {(time.time() - t0) / 3600:.3f} h, exit {codes}")
        if stg == "SMOKE" and not smoke_gate():
            say("GATE FAILED: later stages not run")
            break
    dump(dict(stage=STAGE, kernel_hours=(time.time() - T0) / 3600, ngpu=NGPU,
              gpu_hours=NGPU * (time.time() - T0) / 3600, torch=torch.__version__, transformers=transformers.__version__),
         "run_summary.json")
    say("DONE")
