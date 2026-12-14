"""Within-clip walking-label shuffles for the 694 PIE test tracks (IV-12, add-on A1 TS condition): the walk-pilot rule
(walk_pilot/make_val_shuffles.py, itself the stage0.py rule) applied unchanged to the test clips, seeds 0-4. Written to
internvl/addons/shuffle_test_seed{k}.json; walk_pilot/ is not touched. No crossing label read."""
import json, os, random
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); PILOT = os.path.dirname(os.path.dirname(HERE))
cues = pd.read_csv(os.path.join(PILOT, "seeing_or_reasoning", "cues_test.csv"), usecols=["track_id", "clip", "walking"])
walk = dict(zip(cues.track_id, cues.walking))
by_clip = {c: sorted(g.track_id) for c, g in cues.groupby("clip")}
elig = {c: t for c, t in by_clip.items() if len(t) >= 2}
for seed in range(5):
    rng = random.Random(seed)
    donor = {}
    for c in sorted(elig):
        t = elig[c]
        while True:
            p = t[:]
            rng.shuffle(p)
            if all(a != b for a, b in zip(t, p)):
                break
        donor.update(dict(zip(t, p)))
    assigned = {t: int(walk[d]) for t, d in donor.items()}
    diff = sum(assigned[t] != walk[t] for t in donor) / len(donor)
    json.dump(dict(seed=seed, donor_track=donor, assigned_walking=assigned, frac_assigned_differs=diff,
                   note="test tracks, eligible only (clips with >= 2 tracks)"),
              open(os.path.join(HERE, f"shuffle_test_seed{seed}.json"), "w"), indent=1)
    print(seed, "eligible", len(donor), "of", len(walk), "differs", round(diff, 3))
