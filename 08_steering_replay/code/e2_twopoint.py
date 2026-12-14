#!/usr/bin/env python
"""E2 two-point extrapolation (PREREG Stage 3 addition, P3.7).

predict : reads ONLY the delta in {0, 1} rows of e2_conditions.csv (intermediate rows are skipped while
          reading, never stored), estimates e_adj and e_letter per (layer, evaluator, measure), and writes
          numerical predictions for every intermediate field (identified by layer/field/delta_hat) to
          twopoint_predictions.csv. Prints its sha256 for PREREG.
evaluate: only then reads the intermediate rows and compares (R^2, max error), separately from the full fit.
"""
from __future__ import annotations

import argparse, csv, hashlib, json
from collections import defaultdict
from pathlib import Path

import numpy as np

MEASURES = {"first": "e_first_Q", "actual": "actual_central"}


def is_end(row):
    return row["delta"] != "" and float(row["delta"]) in (0.0, 1.0)


def predict(run):
    ends = defaultdict(lambda: defaultdict(list))   # (layer, evaluator, measure) -> delta -> values
    fields = set()
    with open(run / "e2_conditions.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["delta"] == "":
                continue
            if not is_end(row):
                # only the identity of the field (realised delta) is kept, not its effects
                fields.add((int(row["layer"]), row["field"], row["evaluator"], float(row["delta_hat"]), float(row["delta"])))
                continue
            for m, colname in MEASURES.items():
                ends[(int(row["layer"]), row["evaluator"], m)][float(row["delta"])].append(float(row[colname]))
    est = {}
    for k, d in ends.items():
        e0, e1 = float(np.mean(d[0.0])), float(np.mean(d[1.0]))
        est[k] = dict(e_adj=e0, e_letter=e1 - e0, n0=len(d[0.0]), n1=len(d[1.0]))
    out = []
    for (L, field, ev, dhat, dnom) in sorted(fields):
        for m in MEASURES:
            e = est[(L, ev, m)]
            out.append(dict(layer=L, field=field, evaluator=ev, measure=m, delta=dnom, delta_hat=dhat,
                            e_adj_hat=e["e_adj"], e_letter_hat=e["e_letter"], predicted=e["e_adj"] + dhat * e["e_letter"]))
    p = run / "twopoint_predictions.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    summ = {f"L{k[0]}_{k[1]}_{k[2]}": dict(e_adj=round(v["e_adj"], 5), e_letter=round(v["e_letter"], 5)) for k, v in sorted(est.items())}
    (run / "twopoint_estimates.json").write_text(json.dumps(dict(sha256=sha, n_predictions=len(out), estimates=summ), indent=1), encoding="utf-8")
    print(json.dumps(dict(sha256=sha, n_predictions=len(out), estimates=summ), indent=1))


def r2(y, yh):
    y, yh = np.asarray(y), np.asarray(yh)
    return float(1 - ((y - yh) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def evaluate(run):
    with open(run / "twopoint_predictions.csv", encoding="utf-8") as f:
        pred = {(int(r["layer"]), r["field"], r["evaluator"], r["measure"]): r for r in csv.DictReader(f)}
    obs = {}
    with open(run / "e2_conditions.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["delta"] == "" or is_end(row):
                continue
            for m, colname in MEASURES.items():
                obs[(int(row["layer"]), row["field"], row["evaluator"], m)] = float(row[colname])
    assert set(obs) == set(pred), "prediction/observation keys differ"
    res = {"pooled": {}, "cells": {}}
    for m in MEASURES:
        ks = [k for k in pred if k[3] == m]
        y = [obs[k] for k in ks]; yh = [float(pred[k]["predicted"]) for k in ks]
        res["pooled"][m] = dict(n=len(ks), r2=r2(y, yh), max_abs_err=float(np.max(np.abs(np.subtract(y, yh)))))
        for L in sorted({k[0] for k in ks}):
            for ev in ("AB", "sent"):
                kk = [k for k in ks if k[0] == L and k[2] == ev]
                yy = np.array([obs[k] for k in kk]); yyh = np.array([float(pred[k]["predicted"]) for k in kk])
                ea, el = float(pred[kk[0]]["e_adj_hat"]), float(pred[kk[0]]["e_letter_hat"])
                scale = max(abs(ea), abs(el)); mx = float(np.max(np.abs(yy - yyh)))
                res["cells"][f"{m}_L{L}_{ev}"] = dict(n=len(kk), e_adj_hat=ea, e_letter_hat=el, r2=r2(yy, yyh),
                                                      r2_judged=abs(el) >= 0.1 * abs(ea), max_abs_err=mx, max_err_norm=mx / scale,
                                                      mean_signed_err=float(np.mean(yy - yyh)))
    (run / "twopoint_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["predict", "evaluate"]); ap.add_argument("--run", required=True)
    a = ap.parse_args(); {"predict": predict, "evaluate": evaluate}[a.cmd](Path(a.run))
