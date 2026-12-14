import os
os.chdir(r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot")
p = 'results_P8_S1S4_5seeds.md'
s = open(p, encoding='utf-8').read()
pairs = [
 ("but is the only group above chance on S3 (0.548).",
  "but, together with box x/y + velocity (0.603), is one of the two groups above chance on S3 (ego-only 0.548)."),
 ("with stratified values equal to their raw values (the nuisance is not what they use).",
  "and stratifying by frames-to-end barely changes them (e.g. B-lm F2 0.769 vs 0.761)."),
]
for a, b in pairs:
    if a in s:
        s = s.replace(a, b)
    else:
        print("not found:", a[:50])
open(p, 'w', encoding='utf-8').write(s)

open('deviations.md', 'a', encoding='utf-8').write(
"""- D15: Phase 2 external models BLOCKED (no scores, nothing substituted): no set03 imagery/keypoints locally; set03 videos ~27 GB at 2.9 MB/s (~2.6 h) vs 23 GB free disk; PG+ Drive sample has only set01/set02 and 3D keypoints from an unreleased pipeline; PIEPredict is Keras 2.2.1/TF1 needing VGG16 context features. Details in results_P9_external_models.md. All five checkpoints load with weights_only=True.
- D16: Phase 3 not run because GATE A failed under the frozen rule (B-lm S3-S1 = 0.015 [-0.010, 0.040]).
- D17: Human G0 kit built (p0b_human_blind.csv, 80 shuffled tracks, columns track_id/montage_path/true_end_reason only; key in p0b_human_key.csv which the rater must not open). Not labelled by the agent.
- D18: Matched-window sets rebuilt by p8_build_matched.py with the same rule/rng as p5b (identical counts and nuisance AUCs 0.759/0.727/0.823). Scoring uses mean-of-5-seed logits for binary heads; CR scored by F1 at 2 s (landmarks) and 4 s (windows), as in the pilot.
""")
print("ok")
