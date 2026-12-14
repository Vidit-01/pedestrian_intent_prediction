# Addendum: GPU extraction for Qwen2.5-VL-7B, InternVL3-2B, InternVL3-8B (written before any extraction kernel ran)

Decision (user, 14 Dec 2026): build and run the extraction kernels so the three blocked checkpoints can be scored. Account: own (`siddheshnadkarni`) only.

- **Inputs** match the Qwen-3B audit cache: per track the walking pass on the `person` view and the signal pass on the `scene` view
  (prompt `perception_prompt(cue, "YN")`, unchanged), for PIE train 843, val 239, standard test 694 and the PM set (494 re-sampled + 10 anchors,
  `samples_test_PM.jsonl`, sha256 in `manifest_PM.json`). Data kernels and sha256 gates are the ones used by the probe and SCR-PM runs.
  The frozen 7B/InternVL "best view" for the signal cue is `full`; here `scene` is used on purpose so that all four checkpoints see the same inputs (MT-05).
- **Features**: ENC = vision tower+merger (Qwen) or mlp1 output (InternVL), mean over each frame/group's spatial tokens; VIS(L) = decoder layer L output at the
  visual-token positions pooled the same way. Layers L7 = [3,7,11,14,18,21,25,28] (same relative depth as the 3B layers [4,...,36]); the audit sources are
  ENC and the first six (relative depth of VIS@4 ... @27). Qwen: native 8 temporal groups (2 frames each). InternVL: per-frame states, mean-pooled over
  frame pairs (2g, 2g+1) to the same 8-step grid. Stored fp16.
- **Validation per checkpoint** (same as for 3B): V1 manifest/sha256/ID/label equality; V2 per-source anchor reproducibility (PM-cache anchors vs standard-test features of the
  same window); V3 re-sampled windows are not copies; hooked-vs-unhooked score equality on 20 tracks per split; same-process determinism on the first passes;
  non-finite and missing-key counts. A failed check marks that checkpoint BLOCKED.
- **Everything downstream is unchanged**: PCA-64 per view fit on train, same head, grid, seeds, selection rules (box-only selected once, reused), same bootstrap.
  Source selection per checkpoint on train/val only; the VIS layer index mapping uses relative depth.
- Runs are split in part A (train) and part B (val, test, PM). Account quota or time-guard stops are reported, not worked around by switching accounts.
