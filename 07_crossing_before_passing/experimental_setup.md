# Experimental Setup: Crossing Before Passing

This document gives the datasets, event typing, models, evaluation protocols, experiments, statistics and compute needed to test H1–H7 in `idea.md`. **The pilot that decides whether the full study runs is in `pilot.md` (not yet run).** The annotation audit described in `idea.md` §3 is already done; scripts are in `audit/`.

---

## 1. Datasets

| Dataset | Role | Event-time source | Main outcome type | Notes |
|---|---|---|---|---|
| **PIE** | Primary | `crossing_point` (= first `crossing` frame for 516/519 crossers, per the temporal-validity repo) | Competing risk: "pass" dominates negatives (98.4% border exits, 94.5% with ego > 5 km/h) | GPS speed per frame; official split set01/02/06 train, set04/05 val, set03 test |
| **JAAD_beh / JAAD_all** | Censoring-heavy secondary | Crossers: `crossing_point`. Non-crossers: re-derive from per-frame `cross` labels (the `crossing_point` definition is undocumented for 51/91 beh non-crossers) | Censoring: 40.6% of JAAD_all extra pedestrians end at clip end, 14.1% occluded | No numeric ego speed (categorical vehicle actions only); WACV'21 split (177 train / 29 val / 117 test clips) |
| **PSI 2.0** | Optional extension | Frame-level crossing annotations (check availability) | Unknown; audit first | Only if E1 succeeds on PIE and JAAD |
| **IDD-PeD** | Optional transfer | Check onset annotation | Unknown | The temporal-validity repo reports 81.3% leakage there; audit before use |
| **NightSteps** (arXiv 2611.11583) | Optional external test | Check | Unknown | Night-time; only for the transfer analysis |

---

## 2. Event typing and person-period construction

### 2.1 Outcome rules (frozen in `config.json` before modelling)
For each pedestrian track with frames $[a_i, e_i]$:
1. **Cross (K = 1)** at the crossing onset bin, if the pedestrian crossed in front of the ego.
2. **Pass (K = 2)** at bin $e_i$, if they did not cross **and** the last box touches the image border (margin m = 3%; sensitivity 2% and 5%) **and**, in PIE, ego GPS speed > 5 km/h at $e_i$.
   - Variant 2b: drop the speed condition.
   - Variant 2c: "pass" = the box centre leaves the central conflict corridor (the middle 50% of image width), whichever comes first.
3. **Censored (K = 0)** at $e_i$ otherwise: clip end (within 2 frames of the last frame), full occlusion over the last 3 frames, interior disappearance, or an annotation gap > 5 frames.
4. **"Irrelevant" pedestrians (PIE/JAAD crossing = −1):**
   - main analysis: K = 2 at track end (they did not cross);
   - sensitivity: exclude them as not at risk.

The WACV benchmark folds them into negatives (`int(crossing > 0)` in `pie_data.py`), so the main analysis matches the benchmark population.

### 2.2 Time grid and landmarks
- **Bins:** Δ = 6 frames (0.2 s). Sensitivity: 3 and 12 frames.
- **Delayed entry:** pedestrians enter the risk set at the first bin with ≥ 16 observed frames.
- **Landmarks:** every 15 frames (0.5 s) from entry until the earlier of the event bin or the last observable bin. Each landmark sample has a 16-frame observation history (the same as WACV) and a horizon of H = 20 bins (4 s).
- **Event clipping:** outcomes beyond the horizon are censored at the horizon (administrative censoring).
- **Expected size (PIE):** roughly 15–25k landmark samples. That is about 12 landmarks per track over 1,842 tracks, given median pre-event track lengths of about 196–200 frames; verify in P1. This is a multiple of the 1.4k (WACV) to 4.9k (clean protocol) windows.

### 2.3 Annotations used as covariates
- **Box trajectory:** normalised; plus scale growth rate (looming).
- **Ego:** GPS speed and acceleration (PIE). JAAD's categorical vehicle action is used only in the "with ego" variants.
- **Pose:** optional; OpenPose or ViTPose keypoints, used in the full study only.
- **Frozen visual features:** optional; pooled V-JEPA 2.1-L or DINOv3 features of the pedestrian crop. The cache from the LIA-JEPA pilot can be reused for PIE.
- **Time since first appearance:** included only in ablation A3, to test reliance on observation duration.

---

## 3. Feature sets
| ID | Contents | Purpose |
|---|---|---|
| **F0 exposure proxies** | Ego speed and acceleration history + box height and its growth rate only | Measures how much "time until the car passes" alone explains (H1) |
| **F1 pedestrian kinematics** | Box trajectory (centre, size, velocity), no ego | Pedestrian-only signal |
| **F2 = F1 + ego** | Standard benchmark-style input | Main comparison |
| **F3 = F2 + pose** | Full study | Robustness of conclusions to richer input |
| **F4 = F2 + frozen visual** | Full study | Same, with a foundation-model backbone |

---

## 4. Models
All heads share the **same encoder** for a given feature set, so differences come from the formulation, not capacity.

**Encoders:**
- **E-LR:** flattened features into logistic or multinomial regression. The temporal-validity repo shows LR matches neural families on PIE, so it is a first-class model here.
- **E-GRU:** one-layer GRU, 128 hidden units.
- **E-TF:** two-layer transformer, d = 128.
- **E-FM:** frozen foundation-model features plus a 2-layer MLP (F4 only).

**Heads / formulations:**

| ID | Formulation | Trained on | Role |
|---|---|---|---|
| **B-std** | Binary crossing classifier | WACV windows (TTE 30–60 frames before event) | The field's standard; reproduces benchmark numbers |
| **B-lm** | Binary "cross within H" | Landmarks; pass and censored both labelled 0 | Naive landmark baseline: same samples as CR, wrong estimand |
| **S-cens** | Single-risk hazard, pass treated as censoring | Landmarks | Misspecified control: estimates a "net" hazard under a false independence assumption |
| **CR (main)** | Multinomial logistic cause-specific hazards {cross, pass, none} per bin | Landmarks, censoring-aware likelihood | Proposed |
| **CR-PMF** | DeepHit-style joint PMF over (time, cause), softmax over bins × causes | Landmarks | Alternative parameterisation (Lee et al. 2018); ranking loss optional |
| **Naive-cens** | CR, but censored tracks relabelled as "pass" | Landmarks | Isolates the censoring effect (H4) |

Training: AdamW, early stopping on validation negative log-likelihood (CR) or validation AUC (binary), 5 seeds, class or hazard weighting tuned on validation only.

---

## 5. Evaluation protocols

| Protocol | Samples | Metrics |
|---|---|---|
| **P-std** (comparability) | WACV windows; CR scored by $\hat F_1(s+H)$ | AUC, PR-AUC, F1 at the validation threshold, bAcc |
| **P-phase** (known control) | Phase-matched negatives, using the temporal-validity repo's rule fitted on training positives only | Same as P-std |
| **P-lm** (main) | All test landmarks in the risk set | **Cause-specific cumulative/dynamic AUC** at 1, 2, 3 s with IPCW for censoring and competing risks (Blanche et al. 2013); **competing-risks concordance** (Wolbers et al. 2014); **IPCW Brier score and integrated Brier score** for $F_1$ (Graf et al. 1999, with competing-risk weights); **calibration** of $F_1$ at 1, 2, 3 s (calibration curves, ECE, calibration slope); event-free log-likelihood |
| **P-strat** (anticipation vs. recognition) | P-lm landmarks stratified by pedestrian state: standing / walking parallel / walking toward the road (from PIE `action` labels plus box motion), and by box height | Same as P-lm, per stratum |
| **P-x** (transfer) | Train PIE → test JAAD (and the reverse), F1 features only, plus ego where available | P-lm metrics for cause 1; P-std AUC |

**Reference estimators:**
- **Aalen–Johansen CIFs and Kaplan–Meier curves** per dataset and per covariate stratum: descriptive, and the benchmark for H4.
- **Binary model outputs on landmarks** are scored as if they were $F_1(s+H)$, so all models are compared on one estimand.

---

## 6. Experiments

| ID | Hypothesis | Design | Primary readout |
|---|---|---|---|
| **E1 Audit and event typing** | Motivation | Event typing on PIE/JAAD (§2.1); visual verification (pilot P0b); outcome-type tables; Aalen–Johansen CIFs by dataset | Share of pass / censored / cross; agreement with manual labels |
| **E2 Exposure decomposition** | H1 | (a) **F0-only** CR and binary models on P-std, P-phase and P-lm; (b) for B-std trained on F2, regress test logits on held-out $\hat F_2$ (exposure) and $\hat F_1$ (crossing) from CR; report partial R²; (c) B-std AUC drop from P-std to P-phase to P-lm | F0 AUC on P-std; partial-R² ratio; size of the AUC drop |
| **E3 Formulation comparison** | H2 | B-std vs. B-lm vs. S-cens vs. CR vs. CR-PMF on F1, F2 (and F3/F4 in the full study), same encoder | P-std non-inferiority (−0.02); P-lm cause-1 AUC at 2 s and integrated Brier score |
| **E4 Where ego speed goes** | H3 | CR on F1 vs. F2; change in cause-1 and cause-2 concordance; also the coefficient (LR) or attribution (GRU) of ego features per cause | Ratio of cause-2 to cause-1 degradation |
| **E5 Censoring** | H4 | JAAD: CR vs. Naive-cens vs. B-lm; Aalen–Johansen vs. naive incidence; informative-censoring bounds (censored → cross next bin / → never cross) | CIF difference at 3 s; calibration slope |
| **E6 Horizon consistency** | H5 | Per-horizon binary models (1/2/3 s) vs. one CR model; calibration across horizons; rate of monotonicity violations ($\hat p_{1s} > \hat p_{2s}$) | ECE per horizon; violation rate |
| **E7 Anticipation strata** | H6 | P-strat for E3 models | Per-stratum cause-1 AUC difference CR − B-lm |
| **E8 Transfer** | H7 | P-x | Cause-1 AUC drop vs. B-std AUC drop |

### Ablations
| ID | Ablation | Question |
|---|---|---|
| A1 | Pass definition 2 / 2b / 2c; border margin 2 / 3 / 5% | Are conclusions sensitive to event typing? |
| A2 | Irrelevant pedestrians as pass vs. excluded | Population definition |
| A3 | Add "time since first appearance" as a covariate | Does the model exploit observation duration? (reviewer's point) |
| A4 | Bin width 0.1 / 0.2 / 0.4 s; horizon H = 2 / 4 / 6 s | Discretisation |
| A5 | Landmark spacing 0.25 / 0.5 / 1 s; landmark weighting (per-pedestrian normalisation) | Long tracks dominating |
| A6 | Observation length 16 vs. 32 vs. all past frames | History length |
| A7 | CR multinomial vs. two independent logistic heads vs. CR-PMF | Parameterisation |
| A8 | Delayed entry handled vs. tracks shorter than 46 pre-onset frames dropped (as WACV does) | Left-truncation effect (45/519 PIE crossers) |
| A9 | Equal weighting vs. inverse-landmark-count weighting per pedestrian | Bias toward long-tracked pedestrians |

---

## 7. Statistics and pre-registration
- **Unit of resampling:** the pedestrian (all landmarks of a pedestrian move together), nested in video. Pedestrian-clustered bootstrap, B = 2,000 (10,000 for primary endpoints).
- **Comparisons:** paired, same test pedestrians. Holm correction within each experiment's table.
- **Seeds:** 5 for E3 and E4; 3 for ablations.
- **Primary endpoints (pre-specified):**
  1. **E2:** F0-only AUC on PIE P-std, and the partial-R² ratio (exposure vs. crossing) for B-std logits.
  2. **E3:** CR vs. B-lm cause-1 cumulative/dynamic AUC at 2 s on PIE P-lm (F2), plus non-inferiority of CR vs. B-std on P-std (margin 0.02).
  3. **E4:** ratio of cause-2 to cause-1 concordance loss when ego features are removed.
  4. **E5:** Aalen–Johansen vs. naive crossing incidence at 3 s on JAAD.
- `config.json` freezes event rules, bins, landmarks, splits, metrics and endpoints before any test evaluation. `deviations.md` logs every change.

---

## 8. Literature still to check before writing
- A Semantic Scholar / Google Scholar search, **not possible in this session**, for "pedestrian" + ("censor*" | "competing risk" | "hazard") + (JAAD | PIE | "ego-centric"). Also forward citations of Pop et al. 2019 and of the WACV'21 benchmark.
- Full text of Kvamme & Borgan 2019 (continuous vs. discrete-time neural survival) and Gensheimer & Narasimhan 2019 (Nnet-survival). **Not read**: both were blocked here. Needed for the discretisation and parameterisation defaults in A4 and A7.
- PSI 2.0 and IDD-PeD annotation formats (outcome typing feasibility).
- Whether any 2026 PID paper uses landmark or "dense" sampling over whole tracks without typing outcomes. That would be partial overlap with the sampling claim.

---

## 9. Pilot

The pilot (steps, gates G0–G4, decision rules, budget, outputs, limitations) now lives in **`pilot.md`**, together with its current status (not yet run; only the P0a audit is done).

---

## 10. Full study: compute and timeline (after a positive pilot)

| Block | Compute |
|---|---|
| Pose extraction for PIE/JAAD crops (F3) | ~3–5 GPU-h |
| Frozen V-JEPA 2.1 / DINOv3 features (F4; reuse the PIE cache) | ~3–6 GPU-h |
| E3/E4 with F3/F4 and E-TF, 5 seeds | ~6–10 GPU-h |
| Everything else (LR/GRU, metrics, bootstrap) | CPU |
| **Total** | **~15–25 GPU-h** on Kaggle T4 |

| Week | Work |
|---|---|
| 1 | Pilot (`pilot.md`) |
| 2 | §8 literature checks; full event typing with all variants (A1, A2); PSI/IDD-PeD audit |
| 3 | E2, E3 (F1–F2), E4, E5 |
| 4 | F3/F4 features; E3 repeated; E6, E7 |
| 5 | E8 transfer; ablations A3–A9 |
| 6–7 | Writing; release of event-typing code and person-period datasets |

## 11. Full-study outputs
```
event_typing/            rules, code, typed outcomes for PIE/JAAD (+ PSI/IDD-PeD if feasible)
data/                    person-period landmark datasets, WACV and phase-matched windows
results/                 e1_audit.csv … e8_transfer.csv, ablations.csv
plots/                   Aalen–Johansen CIFs, calibration curves, AUC(t), exposure decomposition
config.json, deviations.md
```

## References used for the design
- **Kotseruba, Rasouli & Tsotsos**, Benchmark for Evaluating Pedestrian Action Prediction, WACV 2021. Read in full: event definition, TTE 30–60, observation 16, overlap 0.6/0.8, splits, Fig. 4a TTE effect.
- **PIE annotations README** and `utilities/pie_data.py` (`_get_crossing`); **JAAD** `jaad_data.py`. Read; non-crosser event = last frame − 3.
- **Rasouli, Kotseruba et al.**, Diving Deeper Into Pedestrian Behavior Understanding, IV 2024. Read: task definitions, TTE-weighted and per-instance metrics.
- **Temporal-validity repository** (arifshekhk8, Sept 2026). README and phase-matched control read.
- **Lee et al.**, DeepHit, AAAI 2018. Read: competing-risks likelihood with censoring; CIF.
- **Ren et al.**, Deep Recurrent Survival Analysis, AAAI 2019. Summary read.
- **Haider et al.**, Effective Ways to Build and Evaluate Individual Survival Distributions (D-calibration), JMLR 2020. Summary read.
- **Bao et al.**, Uncertainty-based Traffic Accident Anticipation (UString), 2020. Summary read: lead-time metrics.
- **Pop et al.**, Multi-Task Deep Learning for Pedestrian Detection, Action Recognition and Time to Cross Prediction, IEEE Access 2019. Abstract read.
- **Methods references (bibliographic check only):**
  - Tutz & Schmid, *Modeling Discrete Time-to-Event Data*, Springer 2016;
  - Putter, Fiocco & Geskus, competing risks tutorial, Stat Med 2007;
  - van Houwelingen, landmarking, Scand J Stat 2007;
  - Fine & Gray, JASA 1999;
  - Graf et al., Stat Med 1999;
  - Blanche et al., Stat Med 2013;
  - Wolbers et al., Biostatistics 2014.
- **Transport survival studies, located via Consensus/OpenAlex (abstracts):** Tiwari et al. 2006; Yang et al. 2015; Kalatian & Farooq 2021; Lanzaro et al. 2026; Zhang et al. 2020; Gankhuyag & Olaverri-Monreal 2023.