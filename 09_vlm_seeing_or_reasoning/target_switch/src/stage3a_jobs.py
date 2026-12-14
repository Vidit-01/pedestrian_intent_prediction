"""Stage 3a: walking correction through Qwen's reader, all 694 PIE test tracks (text-only over cached perception).
Frozen pieces: perception scores (TD3a-c, frozen views), frozen_calib.json (a/b/c), cue_text / text_prompt (3-level control,
as the frozen R4 in TD5), speed sentence, both answer orders.
Variants per calibration m in (a, b, c):
  R4            walking perceived,                       other four perceived
  R4walk        walking oracle,                          other four perceived
  R4walkFP      oracle only where perceived 1 & oracle 0 (else perceived), other four perceived
  R4walkFN      oracle only where perceived 0 & oracle 1 (else perceived), other four perceived
  R2walkwrong   walking perceived,                       other four oracle
Speed on (primary) and off (secondary). Prompts whose exact text was already scored in the frozen test runs (TD5 R4, TC R2)
are not re-run, and identical texts are scored once (text passes are deterministic: determinism 0 in TD5/TC; TS-07).
Writes target_switch/jobs/jobs_TS3A.jsonl (unique texts to score) and target_switch/jobs/map_TS3A.csv
(track x variant x calibration x speed x order -> text hash). Checks: rebuilt R4(a) texts equal the frozen TD5 texts.
Usage: python target_switch/src/stage3a_jobs.py"""
import hashlib, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
ST = os.path.join(os.path.dirname(TS), "seeing_or_reasoning")
sys.path.insert(0, os.path.join(ST, "src"))
from calib import best_scores, perceived_abc  # noqa: E402
from prompts import text_prompt  # noqa: E402

VARIANTS = ["R4", "R4walk", "R4walkFP", "R4walkFN", "R2walkwrong"]
h = lambda t: hashlib.sha256(t.encode()).hexdigest()[:20]


def main():
    rows = {json.loads(l)["ped"]: json.loads(l) for l in open(os.path.join(ST, "outputs", "samples_all", "samples_test_S1.jsonl"))}
    cues = pd.read_csv(os.path.join(ST, "cues_test.csv"), keep_default_na=False).set_index("track_id")
    best = json.load(open(os.path.join(ST, "frozen.json")))["best_view"]
    cal = json.load(open(os.path.join(ST, "frozen_calib.json")))
    d3 = [os.path.join(ST, "outputs", f"t_td3{x}", f"scores_TD3{x}_qwen.parquet") for x in "abc"]
    S = best_scores(d3, best).reindex(list(rows))
    assert not S.isna().any().any(), "missing test perception scores"
    PC = perceived_abc(S, cal)
    O = cues.loc[list(rows)]
    recs = []
    for m in ("a", "b", "c"):
        Pm = PC[m]
        for pid in rows:
            p = Pm.loc[pid]; o = O.loc[pid]
            per = dict(walking=int(p.walking), looking=int(p.looking), intersection=int(p.intersection), control=int(p.control))
            orc = dict(walking=int(o.walking), looking=int(o.looking), intersection=int(o.intersection), control=int(o.control))
            wp, wo = per["walking"], orc["walking"]
            var = {"R4": per, "R4walk": {**per, "walking": wo},
                   "R4walkFP": {**per, "walking": wo if (wp == 1 and wo == 0) else wp},
                   "R4walkFN": {**per, "walking": wo if (wp == 0 and wo == 1) else wp},
                   "R2walkwrong": {**orc, "walking": wp}}
            for v, c in var.items():
                for speed in (True, False):
                    for order in ("YN", "NY"):
                        t = text_prompt(c, speed, order, rows[pid]["v0"], rows[pid]["v1"])
                        recs.append(dict(ped=pid, calib=m, variant=v, speed=speed, order=order, text_hash=h(t), text=t,
                                         walking_used=c["walking"], walking_perceived=wp, walking_oracle=wo))
    M = pd.DataFrame(recs)
    # --- reproduction check against the frozen R4(a) prompts (TD5)
    td5 = pd.read_parquet(os.path.join(ST, "outputs", "t_td5", "scores_TD5_qwen.parquet"))
    fj = {json.loads(l)["key"]: json.loads(l)["text"] for l in open(os.path.join(ST, "jobs", "jobs_D5_test.jsonl"))}
    td5["text_hash"] = td5.key.map(lambda k: h(fj[k]))
    td5["speed"] = td5.speed.astype(bool)
    mine = M[(M.calib == "a") & (M.variant == "R4")].merge(td5[["ped", "speed", "order", "text_hash"]], on=["ped", "speed", "order"],
                                                              suffixes=("", "_frozen"))
    n_eq = int((mine.text_hash == mine.text_hash_frozen).sum())
    print(f"R4(a) rebuilt vs frozen TD5 texts: {n_eq} / {len(mine)} identical (expected {len(rows) * 4})")
    assert n_eq == len(mine) == len(rows) * 4, "R4(a) texts do not reproduce the frozen prompts"
    # --- cached texts: TD5 (R4 a) and TC (R2 oracle)
    tc = pd.read_parquet(os.path.join(ST, "outputs", "t_tc", "scores_TC_qwen.parquet"))
    cj = {}
    for l in open(os.path.join(ST, "jobs", "jobs_C_test.jsonl")):
        j = json.loads(l); cj[j["key"]] = j["text"]
    cached = {h(fj[k]): s for k, s in zip(td5.key, td5.s)}
    cached.update({h(cj[k]): s for k, s in zip(tc.key, tc.s) if k in cj})
    M["cached"] = M.text_hash.isin(cached)
    uniq = M[~M.cached].drop_duplicates("text_hash")
    os.makedirs(os.path.join(TS, "jobs"), exist_ok=True)
    with open(os.path.join(TS, "jobs", "jobs_TS3A.jsonl"), "w", encoding="utf-8") as f:
        for _, r in uniq.iterrows():
            f.write(json.dumps(dict(key=f"ts3a_{r.text_hash}|{r.order}", ped=r.ped, cond="TS3A", variant=r.variant,
                                    speed=bool(r.speed), order=r.order, kind="text", view=None, cues=None, text=r.text)) + "\n")
    M.drop(columns="text").to_csv(os.path.join(TS, "jobs", "map_TS3A.csv"), index=False)
    json.dump({k: float(v) for k, v in cached.items()}, open(os.path.join(TS, "jobs", "cached_text_scores.json"), "w"))
    print(f"prompt slots {len(M)}, unique texts {M.text_hash.nunique()}, cached {int(M.drop_duplicates('text_hash').cached.sum())}, "
          f"to score {len(uniq)}")
    W = M[(M.speed) & (M.order == "YN")]
    print("share of tracks whose walking input differs from perceived:",
          {f"{m}/{v}": round(float((g.walking_used != g.walking_perceived).mean()), 3) for (m, v), g in W.groupby(["calib", "variant"])})
    print("perceived walking vs oracle (a/b/c): FP rate, FN rate:",
          {m: (round(float(((g.walking_perceived == 1) & (g.walking_oracle == 0)).mean()), 3),
               round(float(((g.walking_perceived == 0) & (g.walking_oracle == 1)).mean()), 3)) for m, g in W[W.variant == "R4"].groupby("calib")})


if __name__ == "__main__":
    main()
