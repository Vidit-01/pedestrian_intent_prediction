# Results: Phase 3, architecture gate (NOT RUN)

Phase 3 runs only if GATE A passes. **GATE A failed** (see `results_P8_S1S4_5seeds.md`): B-std's S1-minus-S3 gap is confirmed (0.448 [0.414, 0.480] at F2), but B-lm's S3-minus-S1 gap is not (0.015 [-0.010, 0.040]). Per the frozen `phase2_config.json`, no M0-M6 model was trained and GATE C was not evaluated.

Two observations from Phase 1 that bear on the architecture question (they do not replace the gate):
- The reverse profile (better on S3 than on S1) is present for **CR** (0.112 [0.085, 0.141] at F2) and **B-lm-2s** (0.052 [0.025, 0.079]), absent for B-lm. CR's S1 value (0.641 at F2) is the weak spot that a factorised "when vs which" head, or the mixed-batch fixes (M2/M3), would target.
- If the project continues, the next step would be a revised Gate A that names CR as the landmark comparator. That revision is made after seeing these results, so it would need a fresh test (for example a different split) rather than another run on set03 under the present rule.
