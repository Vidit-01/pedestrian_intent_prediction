#!/usr/bin/env python
"""E2 (05_EXPERIMENT_PLAN.md): answer-letter confound sweep on Qwen2.5-1.5B-Instruct (fp16), SST-2 multiple choice.

Theorem 1 test: a sentiment field built from a contrast set whose correct answer letter is imbalanced by delta
has first-order effect e(beta_c) + delta * e(beta_z), with beta_c / beta_z the adjusted sentiment / letter
fields from an independent balanced pool. 05 kill test: R^2 of the actual (small, central-difference) edit
effect against the first-order prediction. Preregistered in PREREG.md, Stage 3.

Steps (each cached in --out so the run can resume):
  gate    : accuracy on Q (SST-2 validation, 872, letter balanced within sentiment), throughput
  acts    : last-token residuals at layers LAYERS for the pool and contrast sentences, both option orders
  grads   : per-sample gradients of F_AB and F_sent wrt those residuals on Q
  analyze : fields, first-order effects, actual edits, R^2, rho, figures
"""
from __future__ import annotations

import argparse, csv, json, math, time
from pathlib import Path

import numpy as np
import torch

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LAYERS = (8, 14, 20)
DELTAS = (0.0, 0.25, 0.5, 0.75, 1.0)
R = 4
N_POOL, N_CON, N_SET = 750, 1500, 400       # per sentiment
SEED = 20261204


class Log:
    def __init__(self, path): self.f = open(path, "a", encoding="utf-8")
    def __call__(self, *a):
        s = " ".join(str(x) for x in a); print(s, flush=True); self.f.write(s + "\n"); self.f.flush()


def jdump(o, p):
    def conv(x):
        if isinstance(x, np.floating): return float(x)
        if isinstance(x, np.integer): return int(x)
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.bool_): return bool(x)
        raise TypeError(type(x))
    Path(p).write_text(json.dumps(o, indent=1, default=conv), encoding="utf-8")


# ----------------------------------------------------------------------------- data / prompts
def load_data():
    import datasets
    d = datasets.load_dataset("stanfordnlp/sst2")
    val = [(r["sentence"].strip(), int(r["label"])) for r in d["validation"]]
    vset = {s for s, _ in val}
    seen, tr = set(), []
    for r in d["train"]:
        s = r["sentence"].strip()
        if len(s.split()) >= 6 and s not in seen and s not in vset:
            seen.add(s); tr.append((s, int(r["label"])))
    return tr, val


def split_train(tr):
    rng = np.random.default_rng(SEED)
    pos = [x for x in tr if x[1] == 1]; neg = [x for x in tr if x[1] == 0]
    pos = [pos[i] for i in rng.permutation(len(pos))]; neg = [neg[i] for i in rng.permutation(len(neg))]
    pool = pos[:N_POOL] + neg[:N_POOL]
    con = pos[N_POOL:N_POOL + N_CON] + neg[N_POOL:N_POOL + N_CON]
    return pool, con


def make_Q(val):
    """letter exactly balanced within each sentiment."""
    rng = np.random.default_rng(SEED + 1)
    order = np.zeros(len(val), int)
    for lab in (0, 1):
        ix = np.array([i for i, (_, l) in enumerate(val) if l == lab])
        ix = ix[rng.permutation(len(ix))]
        order[ix[: len(ix) // 2]] = 1
    return order


def prompt(tok, sentence, order):
    o1, o2 = ("positive", "negative") if order == 0 else ("negative", "positive")
    user = (f'Review: "{sentence}"\n\nWhat is the sentiment of this review?\nA. {o1}\nB. {o2}\n\n'
            "Answer with the letter only.")
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


def correct_is_A(label, order):
    return int((label == 1 and order == 0) or (label == 0 and order == 1))


# ----------------------------------------------------------------------------- model
def load(dev):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters(): p.requires_grad_(False)
    ids = {L: tok.encode(L, add_special_tokens=False) for L in ("A", "B")}
    assert all(len(v) == 1 for v in ids.values()), ids
    return tok, model, ids["A"][0], ids["B"][0]


def encode(tok, texts, dev):
    b = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    pos = (b["attention_mask"].cumsum(-1) - 1).clamp_min(0)
    return b["input_ids"], b["attention_mask"], pos


def readouts(logits_last, idA, idB, orders):
    lA, lB = logits_last[:, idA].float(), logits_last[:, idB].float()
    fab = lA - lB
    sgn = torch.as_tensor(1 - 2 * np.asarray(orders), device=fab.device, dtype=fab.dtype)  # order0: A=positive
    return fab, sgn * fab


class Hook:
    """adds vec (at layer output = hidden_states[layer]) at the last position."""
    def __init__(self): self.vec = None
    def __call__(self, mod, inp, out):
        if self.vec is None: return out
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone(); h[:, -1, :] += self.vec.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


# ----------------------------------------------------------------------------- steps
@torch.no_grad()
def run_F(model, tok, texts, orders, idA, idB, dev, bs=32):
    FA, FS = [], []
    for s in range(0, len(texts), bs):
        ids, am, pos = encode(tok, texts[s:s + bs], dev)
        lg = model(input_ids=ids, attention_mask=am, position_ids=pos).logits[:, -1]
        a, b = readouts(lg, idA, idB, orders[s:s + bs]); FA.append(a.cpu()); FS.append(b.cpu())
    return torch.cat(FA).numpy().astype(np.float64), torch.cat(FS).numpy().astype(np.float64)


@torch.no_grad()
def acts(model, tok, texts, dev, bs=32):
    out = {L: [] for L in LAYERS}
    for s in range(0, len(texts), bs):
        ids, am, pos = encode(tok, texts[s:s + bs], dev)
        hs = model(input_ids=ids, attention_mask=am, position_ids=pos, output_hidden_states=True).hidden_states
        for L in LAYERS: out[L].append(hs[L][:, -1].float().cpu())
    return {L: torch.cat(v).numpy().astype(np.float64) for L, v in out.items()}


def grads(model, tok, texts, orders, idA, idB, dev, bs=8):
    G = {(f, L): [] for f in ("AB", "sent") for L in LAYERS}
    emb = model.get_input_embeddings()
    for s in range(0, len(texts), bs):
        ids, am, pos = encode(tok, texts[s:s + bs], dev)
        e = emb(ids).detach().requires_grad_(True)
        out = model(inputs_embeds=e, attention_mask=am, position_ids=pos, output_hidden_states=True)
        hs = [out.hidden_states[L] for L in LAYERS]
        fab, fs = readouts(out.logits[:, -1], idA, idB, orders[s:s + bs])
        for j, (name, F) in enumerate((("AB", fab), ("sent", fs))):
            gs = torch.autograd.grad(F.sum(), hs, retain_graph=(j == 0))
            for L, g in zip(LAYERS, gs): G[(name, L)].append(g[:, -1].float().cpu())
        del out, hs
    return {k: torch.cat(v).numpy().astype(np.float64) for k, v in G.items()}


@torch.no_grad()
def edit_effect(model, tok, texts, orders, idA, idB, dev, layer, vec, base, bs=32):
    """central difference (F(+vec) - F(-vec))/2 averaged; also one-sided +."""
    hook = Hook(); h = model.model.layers[layer - 1].register_forward_hook(hook)
    try:
        res = {}
        for sgn in (1, -1):
            hook.vec = torch.as_tensor(sgn * vec, device=dev, dtype=torch.float32)
            res[sgn] = run_F(model, tok, texts, orders, idA, idB, dev, bs)
    finally:
        h.remove()
    out = {}
    for j, f in enumerate(("AB", "sent")):
        out[f] = dict(central=float(np.mean((res[1][j] - res[-1][j]) / 2)), plus=float(np.mean(res[1][j] - base[j])))
    return out


# ----------------------------------------------------------------------------- main
def main(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "log_e2.txt"); dev = "cuda"; t0 = time.time()
    tr, val = load_data(); pool, con = split_train(tr); qord = make_Q(val)
    log(f"[data] train usable {len(tr)}; pool {len(pool)}; contrast pool {len(con)}; Q {len(val)} (pos {sum(l for _, l in val)})")
    tok, model, idA, idB = load(dev)
    Qtext = [prompt(tok, s, o) for (s, _), o in zip(val, qord)]
    Qlab = np.array([l for _, l in val]); Qz = np.array([correct_is_A(l, o) for (_, l), o in zip(val, qord)])
    (out / "example_prompt.txt").write_text(Qtext[0], encoding="utf-8")

    # ---- gate
    gp = out / "gate.json"
    t = time.time(); FA, FS = run_F(model, tok, Qtext, qord, idA, idB, dev); dt = time.time() - t
    pred_A = FA > 0
    acc = float(np.mean(pred_A == (Qz == 1)))
    gate = dict(accuracy=acc, acc_by_order={int(o): float(np.mean((pred_A == (Qz == 1))[qord == o])) for o in (0, 1)},
                acc_by_label={int(l): float(np.mean((pred_A == (Qz == 1))[Qlab == l])) for l in (0, 1)},
                frac_pred_A=float(pred_A.mean()), mean_F_AB=float(FA.mean()), prompts_per_s=len(Qtext) / dt,
                margin_sent=float(FS[Qlab == 1].mean() - FS[Qlab == 0].mean()),
                margin_AB_letter=float(FA[Qz == 1].mean() - FA[Qz == 0].mean()), passed=acc >= 0.80)
    jdump(gate, gp); log(f"[gate] {json.dumps(gate)}")
    if not gate["passed"]:
        log("[gate] FAILED: accuracy < 0.80 -> stop"); return
    base_full = (FA, FS)

    # ---- activations (pool + contrast pool, both orders)
    ap_ = out / "acts.npz"
    if ap_.exists():
        Z = np.load(ap_); A = {k: Z[k] for k in Z.files}
    else:
        t = time.time(); A = {}
        for name, data in (("pool", pool), ("con", con)):
            for o in (0, 1):
                h = acts(model, tok, [prompt(tok, s, o) for s, _ in data], dev)
                for L in LAYERS: A[f"{name}_o{o}_L{L}"] = h[L]
        np.savez(ap_, **A); log(f"[acts] {time.time()-t:.0f}s")
    # ---- gradients on Q
    gp_ = out / "grads_Q.npz"
    if gp_.exists():
        Z = np.load(gp_); G = {(k.split("_")[0], int(k.split("_L")[1])): Z[k] for k in Z.files}
    else:
        t = time.time(); G = grads(model, tok, Qtext, qord, idA, idB, dev)
        np.savez(gp_, **{f"{f}_L{L}": v for (f, L), v in G.items()}); log(f"[grads] {time.time()-t:.0f}s")

    # ---- Q_edit subset by the preregistered rule
    n_edits = len(LAYERS) * (len(DELTAS) * R + 2) * 2
    est_full = n_edits * len(Qtext) / gate["prompts_per_s"]
    rng = np.random.default_rng(SEED + 2)
    if est_full > 2 * 3600:
        qe = np.sort(rng.permutation(len(Qtext))[: len(Qtext) // 2])
    else:
        qe = np.arange(len(Qtext))
    log(f"[edits] estimated full-Q edit time {est_full/60:.1f} min -> using {len(qe)} prompts")
    Qe_text = [Qtext[i] for i in qe]; Qe_ord = qord[qe]
    base_e = (base_full[0][qe], base_full[1][qe])

    pool_lab = np.array([l for _, l in pool]); con_lab = np.array([l for _, l in con])
    res = dict(gate=gate, n_q_edit=len(qe), layers={})
    rows_csv = []
    for L in LAYERS:
        # pool: 3000 rows = pool sentences x both orders; c ⟂ z exactly
        Hp = np.vstack([A[f"pool_o0_L{L}"], A[f"pool_o1_L{L}"]])
        cp = np.concatenate([pool_lab, pool_lab]).astype(float)
        zp = np.concatenate([[correct_is_A(l, 0) for l in pool_lab], [correct_is_A(l, 1) for l in pool_lab]]).astype(float)
        X = np.column_stack([np.ones(len(cp)), cp, zp]); B, *_ = np.linalg.lstsq(X, Hp, rcond=None)
        beta_c, beta_z = B[1], B[2]
        mu_c = Hp[cp == 1].mean(0) - Hp[cp == 0].mean(0)
        inter = (Hp[(cp == 1) & (zp == 1)].mean(0) - Hp[(cp == 0) & (zp == 1)].mean(0)) - (Hp[(cp == 1) & (zp == 0)].mean(0) - Hp[(cp == 0) & (zp == 0)].mean(0))
        hn = float(np.median(np.linalg.norm(np.vstack([A[f"pool_o0_L{L}"], A[f"pool_o1_L{L}"]]), axis=1)))
        s = 0.05 * hn / float(np.linalg.norm(beta_c))
        gbar = {f: G[(f, L)].mean(0) for f in ("AB", "sent")}
        gbar_e = {f: G[(f, L)][qe].mean(0) for f in ("AB", "sent")}
        fields = {"beta_c": (beta_c, None, None, None), "beta_z": (beta_z, None, None, None)}
        rng_f = np.random.default_rng(SEED + 100 + L)
        Hc = {o: A[f"con_o{o}_L{L}"] for o in (0, 1)}
        pos_ix = np.where(con_lab == 1)[0]; neg_ix = np.where(con_lab == 0)[0]
        for d in DELTAS:
            for r in range(R):
                P = rng_f.choice(pos_ix, N_SET, replace=False); Nn = rng_f.choice(neg_ix, N_SET, replace=False)
                kP = int(round(N_SET * (1 + d) / 2)); kN = int(round(N_SET * (1 - d) / 2))
                zP = np.zeros(N_SET, int); zP[rng_f.permutation(N_SET)[:kP]] = 1
                zN = np.zeros(N_SET, int); zN[rng_f.permutation(N_SET)[:kN]] = 1
                # positive with correct A -> order 0 ; negative with correct A -> order 1
                hP = np.stack([Hc[0 if z else 1][i] for i, z in zip(P, zP)])
                hN = np.stack([Hc[1 if z else 0][i] for i, z in zip(Nn, zN)])
                fields[f"M_d{d}_r{r}"] = (hP.mean(0) - hN.mean(0), d, float(zP.mean() - zN.mean()), r)
        lres = dict(s=s, median_h_norm=hn, norms=dict(beta_c=float(np.linalg.norm(beta_c)), beta_z=float(np.linalg.norm(beta_z)),
                    mu_c=float(np.linalg.norm(mu_c)), interaction=float(np.linalg.norm(inter))),
                    interaction_over_beta_c=float(np.linalg.norm(inter) / np.linalg.norm(beta_c)),
                    e_interaction={f: float(gbar[f] @ inter) for f in gbar}, cos_beta_c_beta_z=float(beta_c @ beta_z / np.linalg.norm(beta_c) / np.linalg.norm(beta_z)),
                    e_beta_c={f: float(gbar[f] @ beta_c) for f in gbar}, e_beta_z={f: float(gbar[f] @ beta_z) for f in gbar},
                    rho_sent=float(gbar["sent"] @ mu_c) / gate["margin_sent"], rho_letter_AB=float(gbar["AB"] @ beta_z) / gate["margin_AB_letter"],
                    margin_sent_Q=gate["margin_sent"], margin_letter_Q=gate["margin_AB_letter"])
        log(f"[L{L}] s={s:.4f} |h|={hn:.1f} |beta_c|={lres['norms']['beta_c']:.2f} |beta_z|={lres['norms']['beta_z']:.2f} "
            f"e(beta_c) {lres['e_beta_c']} e(beta_z) {lres['e_beta_z']} rho_sent {lres['rho_sent']:.3f} rho_letter {lres['rho_letter_AB']:.3f} |I|/|bc| {lres['interaction_over_beta_c']:.3f}")
        t = time.time()
        for name, (vec, d, dhat, r) in fields.items():
            act = edit_effect(model, tok, Qe_text, Qe_ord, idA, idB, dev, L, s * vec, base_e)
            for f in ("AB", "sent"):
                e1 = float(gbar[f] @ vec); e1e = float(gbar_e[f] @ vec)
                if d is None:
                    pred = e1
                else:
                    pred = float(gbar[f] @ beta_c + dhat * (gbar[f] @ beta_z))
                pred_e = float(gbar_e[f] @ beta_c + (dhat if d is not None else 0) * (gbar_e[f] @ beta_z)) if d is not None else e1e
                rows_csv.append(dict(layer=L, field=name, delta=d if d is not None else "", delta_hat=dhat if dhat is not None else "",
                                     resample=r if r is not None else "", evaluator=f, s=s, e_first_Q=e1, e_thm1_pred_Q=pred,
                                     e_first_Qe=e1e, e_thm1_pred_Qe=pred_e, first_order_scaled_Qe=s * e1e,
                                     thm1_scaled_Qe=s * pred_e, actual_central=act[f]["central"], actual_plus=act[f]["plus"],
                                     norm_field=float(np.linalg.norm(vec))))
        log(f"[L{L}] {len(fields)} fields edited in {time.time()-t:.0f}s")
        res["layers"][L] = lres
    with open(out / "e2_conditions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0])); w.writeheader(); w.writerows(rows_csv)
    res["seconds"] = time.time() - t0
    jdump(res, out / "e2_fields.json")
    log(f"[done] {res['seconds']:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    main(ap.parse_args())
