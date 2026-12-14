# Stage 3 (text-only) pre-registration

Committed before any Stage 3 pass runs. Follows `AGENT_PROMPT.md` §Stage 3 as reduced by the Stage 3a futility rule (`stage3a_prereg.md`; verdict INERT, WP-16): every write arm (PA, PB, WF, WS, WR) is dropped. Approved by the user on 11 Dec 2026 ("Keep running whatever is needed now").

## Data
- **Tracks:** all 1,082 PIE train + val tracks (34 clips), in the 34-clip folds (`folds_34clips.json`). No PIE test, no JAAD.
- **Crossing labels** are read only for the AUCs and contrasts below.

## Passes (each track, both answer orders, all in one session on one GPU; GPU index and UUID logged per pass)
| Pass | Prompt |
|---|---|
| P0 | frozen R0-C2, unchanged (recomputed in this run, never read from cache; WP-14) |
| PT-walk | "The pedestrian is walking." on its own line just before the question line |
| PT-stand | "The pedestrian is standing still." in the same place |

6,492 passes. Per-track score = mean of the two answer orders' s = logP(Yes) − logP(No).

## Conditions
| ID | Score per track |
|---|---|
| C0 | P0 |
| T1 | true walking → PT-walk, else PT-stand |
| TF | the opposite of T1 (diagnostic) |
| TS | shuffled walking label (seed 0) → PT-walk or PT-stand |

Shuffle: train tracks use `shuffle_seed{k}.json` (Stage 0); val tracks use `shuffle_val_seed{k}.json` (the same rule on the 11 val clips, WP-17). Every one of the 1,082 tracks is in a clip with ≥ 2 tracks, so all are shuffle-eligible. Seeds 1–4 are sensitivity only.

## Statistics
- AUC per condition. Paired clip-cluster bootstrap, B = 2,000, seed 0, resampling the 34 clips; a statistic is recomputed only when both classes are present.
- One-sided p = (1 + #{Δ* ≤ 0}) / (B + 1).
- **Holm family (primary, 2 tests):** (1) T1 − C0 > 0; (2) T1 − TS > 0. These are the text counterparts of the brief's W1 − C0 and W1 − WS; the W1 − T1 test has no write arm left.
- **Diagnostics (not tested, not gates):** TF − C0 (expected < 0); TS − C0; seeds 1–4 for T1 − TS; P0 vs cached R0-C2 (max |Δs|, number > 1e-3).

## Decision rule (the brief's §3.4, write rows removed; δ = 0.03 AUC, WP-14)
| Result | Decision |
|---|---|
| T1 − C0 clear (Holm p < 0.05) | **Use text** (the write is inert, WP-16): deliver walking as text or through the cue route; next is better walking measurement (Stage 4), after user approval |
| Upper 95 % CI bound of T1 − C0 < δ | **Stop, low payoff:** annotated walking can't buy a meaningful gain for the direct answer through the text channel; deliver the walking repair through the cue route (R3) |
| T1 − C0 clear but T1 − TS not clear | Use text, but **label specificity unresolved**: report the share of tracks whose label changed under shuffling |
| Anything else | **Inconclusive:** report which gains (≥ δ or < δ) remain compatible with each CI, and stop |

## Descriptive (Stage 3b, never used for decisions)
- Per-track Δs(PT-walk − PT-stand), split by true walking label and by crossing label.
- C0 and T1 AUC by frozen scale tercile; train vs val split.
