# Stage 3a response check: pre-registration

Fixed by Siddhesh's decision of 10 Dec 2026 (item 2b). Committed before any Stage 3a pass runs.

**Amendment (brief of 10 Dec evening, B3; WP-15), committed before any Stage 3a pass runs:** the track pool is PIE train + val (1,082 tracks, 34 clips), the out-of-fold directions come from the 34-clip Stage 2 freeze, and Site B is out of Stage 3, so the "drop" list no longer names PB. The rule itself (thresholds, measure, decision) is unchanged.

## Tracks and passes

- **Tracks:** 100 PIE train + val tracks, drawn with seed 0 and stratified by walking label only.
  - Allocation is proportional to the 1,082 train + val tracks (423 walking, 659 not walking), so 39 walking and 61 not walking.
  - Selection: `random.Random(0)` draws 41 from the sorted walking IDs, then 59 from the sorted non-walking IDs, with the same generator.
  - No crossing label is read.
- **Passes:** every track runs in both answer orders, giving 800 passes in total:
  - **PT-walk:** R0-C2 with "The pedestrian is walking." on its own line just before the question line.
  - **PT-stand:** the same with "The pedestrian is standing still."
  - **PA-walk:** a Site A write setting z = ⟨w_f, h⟩ to μ⁺_f.
  - **PA-stand:** the same write to μ⁻_f.
- **Write details:**
  - f is the track's own outer fold in the 34-clip folds (`folds_34clips.json`), and its layer, w_f and μ±_f come from `frozen_walk_pilot.json`. That direction was fitted without the track's fold.
  - Δ = (z* − z̄)·w/‖w‖², with z̄ taken from the current pass. The same Δ is added to every box-region token in every temporal group.
- **Run conditions:**
  - All 8 passes of a track run back to back on one GPU in one session.
  - The GPU index and UUID are logged for every pass.

## Measure

- Per track: Δs_write = mean over the two orders of [s(PA-walk) − s(PA-stand)].
- Per track: Δs_text = mean over the two orders of [s(PT-walk) − s(PT-stand)].
- s = logP(Yes) − logP(No).

## Futility rule

- **The write arm is inert if both of these hold:**
  - median over tracks of |Δs_write| < 0.05;
  - median |Δs_write| < 0.10 × median |Δs_text|.
- **If inert:**
  - Drop all write arms (PA, WF, WS, WR).
  - Record the decision as "write inert at this site; use text or the cue route".
  - Stage 3 becomes text-only: P0, PT-walk and PT-stand.
- **If not inert:** Stage 3 runs without Site B: P0, PT-walk, PT-stand, PA-walk, PA-stand and PR. That is 6 passes per track and order.
- **Either way:**
  - C0 is recomputed in the same run as the interventions, never read from the cache.
  - Each track's conditions run in one session on one card.
  - The GPU ID is logged for every pass.

## Reported descriptively, never used for the decision

- The median and IQR of Δs_write and of Δs_text.
- No crossing label is read and no crossing AUC is computed in 3a.

- The distributions of Δs_write and Δs_text, and their split by true walking label.
- Write accuracy: the measured z after the write against z*.
- The per-token ‖Δ‖.
