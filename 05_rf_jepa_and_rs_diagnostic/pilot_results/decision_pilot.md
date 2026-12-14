# decision_pilot.md: Is RF-JEPA worth pursuing?

*Merged from the Kaggle runs. Config hash (sha256 of pilot_config.json, written before any model was trained): `4181f203e305210dc65fecb343227a1536a8d8575512fea46e3751e7722fda3f`.*

## Decision: **STOP**

- G1 failed: current models do not fail specifically on reactive entities in ReactGrid. Check once that the reactive behaviours are strong enough (P0 and the Oracle ratio). If they are, the idea is dead.

## Gates

| Gate | Result | Key numbers |
|---|---|---|
| G1 Problem exists | FAIL | {"lewm": {"ratio": 1.0790697654633765, "ci": [0.9824698004291238, 1.1810686970945847]}, "cf": {"ratio": 1.4097852940642837, "ci": [1.3060683952220224, 1.5220331918277552]}, "oracle_ratio": 1.002318102984719} |
| G2 Beats CF-JEPA+a | PASS | {"reactive_ratio": 0.7740978128392455, "reactive_ci": [0.5075613074405223, 1.0907407822476314], "reactive_ok": true, "exo_ok": true, "exo_ratio": 0.9074581299267863} |
| G3 Per-agent matters | PASS | {"lookalike_ratio": 0.5288676135621412, "ci": [2.498900645425851, 2.8740641084651424]} |
| G4 Reactivity recoverable | FAIL | {"auroc_r": 0.6376596389269363, "ci": [0.6085003218373048, 0.6673310013340005], "auroc_gamma": 0.6011192326237321, "beats_gradnorm": false, "diff_ci": [-0.018067134870297367, 0.056941019920666136], "spearman": 0.12276164972898927} |
| G5 Identification, not leakage | FAIL | {"gap": -0.17051336209287538, "gap_ci": [-0.19629270221024445, -0.14796352833644943], "monotone": false, "aurocs": {"0.0": 0.8081730010198117, "0.1": 0.7429690600238098, "0.3": 0.6376596389269363, "1.0": 0.7379510746425325}, "leakage_r2": -0.003994901974995931} |
| G6 No PushT regression | FAIL | official LeWM 88.0% (published 96.0, gap -8.0); trained LeWM 36.0%, RF-JEPA 36.0%; Δ +0.0 pts, CI [-10.666666666666663, 10.01666666666659]; T-block reactivity [{'r_agent': 0.02383994683623314, 'r_block': 0.0002890494652092457, 'err_with_code_block': 0.021216891705989838, 'err_no_code_block': 0.20666047930717468, 'err_with_code_agent': 0.03201627358794212, 'err_no_code_agent': 0.3829488456249237}, {'r_agent': 0.018914852291345596, 'r_block': 0.0014454479096457362, 'err_with_code_block': 0.019411243498325348, 'err_no_code_block': 0.2008785903453827, 'err_with_code_agent': 0.027689382433891296, 'err_no_code_agent': 0.2686072587966919}, {'r_agent': 0.03325175121426582, 'r_block': 0.006312642712146044, 'err_with_code_block': 0.01636190339922905, 'err_no_code_block': 0.10483533143997192, 'err_with_code_agent': 0.03450555354356766, 'err_no_code_agent': 0.4047630727291107}] |

Runs completed: 60 of 60. ReactGrid session 9.4 h, PushT session 4.1 h.

## Known pilot limitations

- **Ground-truth masks:** real-world entity extraction is not tested.
- **RF-shared is a proxy for Iso-Dream++.** The official Iso-Dream++ comparison is in the full study. A G3 pass is necessary, not sufficient.
- **One standard benchmark (PushT),** at a reduced training budget.
- **ReactGrid is ours.** Reviewers will want results on others' benchmarks and a second reactive environment.
- 3 seeds; treat borderline passes as "investigate".

Deviations from the plan are in `deviations.md`.

## Reading these results (added after the run)

- **G1 tested token-level adaptations of LeWM and CF-JEPA, not the published global-latent models.** All models were given ground-truth entity tokens so that G2 is a fair kill test (`deviations.md` item 1). That also strengthens the G1 baselines: token-level LeWM predicts followers well (1.45 px). The global-latent references (`lewmg`, `cfg`) gave unusable readouts (40-98 px errors, worse than chance on a 64 px arena), so G1 is unanswered for the published forms.
- **pilot.md's G1 check:** reactive behaviours are strong enough (stay-put error 6.05 px reactive vs 2.94 px exo; P0 reactive 2.09 vs exo 2.21; Oracle ratio 1.00), so reactive entities are not intrinsically harder.
- **G2's pass comes entirely from yielders** (energy distance 2.78 vs 6.29). RF-JEPA is worse than CF-JEPA+a on followers (2.55 vs 1.65 px) and slightly better on avoiders (2.80 vs 3.09). A deterministic baseline is penalised by the energy distance on stochastic entities, so this shows the value of sampling responses, not of per-agent factorisation as such.
- **G3 may be overstated.** RF-shared squeezes six entities into one 192-d token, and its gap is as large on regular mixed (0.48) as on look-alike (0.53), contrary to the pilot's expectation that appearance helps a shared latent. That suggests a capacity handicap of the proxy rather than an identity effect.
- **G4 is unstable across seeds:** r_i AUROC per seed 0.34, 0.77, 0.80 (mean 0.64); the gradient-norm baseline is no worse (0.62).
- **G5 goes the wrong way:** AUROC is highest at σ = 0 (0.81) and lowest at σ = 0.3 (0.64). The σ = 0.3 value includes the bad seed and used a 1,000-episode dataset while the other σ values used 500, so the sweep is hard to interpret. The leakage probe is clean (R² ≈ 0 for exogenous codes).
- **G6:** the official LeWM weights scored 88% on the 50 episodes vs the published 96% (gap -8, outside the ±5 tolerance; one 50-episode draw has a standard error of about 4.6 points). pilot.md says to fix the harness before comparing, so the G6 comparison is not valid under the plan. As run: trained LeWM 36.0% and RF-JEPA 36.0% (Δ 0.0, CI [-10.7, +10.0]), so non-inferiority at 5 points is unresolved. RF-JEPA's T-block r_i is low (0.0003-0.006), but removing its latent action raises its prediction error 6-10×, so the block's change is not explained by ψ(a) alone.
- **G1 follow-up on the published forms (9 Nov):** 30,000 steps (5x longer) still left the global-latent LeWM and CF-JEPA at 18.8 px on a linear probe of true latents, against a pre-set validity limit of 6 px. Under the rule fixed before that run, no G1 verdict is drawn for them, and STOP stands. See `RESULTS.md` §8.
