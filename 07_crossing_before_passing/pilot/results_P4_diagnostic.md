# Results: gap diagnostic (follow-up to the pilot review)

Run 2026-11-20, `code/diag_gap.py`, table in `results/diag_gap.csv`. Same B-std / B-lm / CR GRU models (mean of 3 seeds), PIE test set. No retraining. Question: is the 0.87 (windows) to ~0.5 (landmarks) drop an implementation or sample-selection artifact, or a real difference in what is being scored?

| Subset of test landmarks (positives = crossing within 2 s) | B-std F0 | B-std F1 | B-std F2 | B-lm F2 | CR F2 |
|---|---|---|---|---|---|
| Own WACV windows (reference) | 0.871 | 0.926 | 0.878 | 0.708 | 0.676 |
| S1: cross vs pass, both 1-2 s before outcome | 0.895 | 0.957 | 0.904 | 0.737 | 0.604 |
| S2: cross vs pass, both within 2 s | 0.916 | 0.965 | 0.923 | 0.806 | 0.676 |
| S3: cross vs event-free beyond 2 s | 0.410 | 0.497 | 0.543 | 0.728 | 0.750 |
| S4: cross vs all non-cross (P-lm, unweighted) | 0.478 | 0.560 | 0.594 | 0.739 | 0.740 |

(counts: 719 crossing landmarks, 1,888 pass-within-2 s, 12,151 event-free beyond 2 s)

## Reading
- **Not an implementation artifact.** When the landmark pipeline is restricted to the window-like contrast (cross vs pass shortly before the outcome), B-std scores 0.90-0.92, matching its window AUC. The feature and landmark code reproduce the window result.
- **The collapse comes from one comparison: crossing vs pedestrians with no outcome in the next 2 s (S3).** There B-std is at or below chance (F0 0.41). Windows never contain that contrast: every window negative is 30-60 frames from its track end (the class-dependent anchor; AUC of `r` alone on these windows is 1.00).
- **So what the benchmark-window AUC rewards is cross-vs-pass discrimination, and exposure-only features (F0, ego speed and box size) do that well (0.90-0.92 on S1/S2).** That fits the "crossing before passing" account for the PIE label. It does not say benchmark windows are "wrong": the two protocols answer different questions, and the review's caution holds that the drop alone does not prove the protocol caused it.
- **The landmark-trained models show the reverse profile.** B-lm and CR are good at S3 (0.73-0.75) but weaker on S1 (B-lm 0.74, CR 0.60): they rank "crossing soon" above "nothing soon" but do not separate crossing from passing among imminent events. CR's weakness on S1 is a real limitation of the current formulation, not just a benchmark mismatch.
- Not tested here: what B-std learns on S3 (why F0 goes below 0.5; plausibly low ego speed far from the car looks like "crossing" to a model trained only against fast-moving passes). This is a hypothesis, not a result.

## Not done (still open from the review)
- **G0**: needs the author's labels (`p0b_sample.csv`, `p0b_jaad_strips/`; 30 PIE videos to download).
- **Phase-matched control**: cannot be checked without the temporal-validity repository's code or numbers. Treat P-phase (0.475) as unverified.
