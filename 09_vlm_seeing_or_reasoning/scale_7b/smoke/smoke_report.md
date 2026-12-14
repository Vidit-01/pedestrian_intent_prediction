# Qwen2.5-VL-7B Kaggle smoke test: report (8 Dec 2026)

PIE val, 10 tracks (5 crossers, 5 non-crossers). 220 jobs per pass, 2 passes per session, 2 sessions (`pid-vlm-7b-smoke-a`, `-b`, each on its own T4 ×2 machine). No analysis, no test scores. Raw outputs: `outputs/{a,b}/`. Decisions: `../deviations_7b.md` (S7-01 to S7-11).

| Item | Result |
|---|---|
| Hardware used | Kaggle GPU T4 ×2 (14.6 GB each), both sessions |
| Loads in fp16? | **Yes.** `device_map="auto"`: vision tower, embeddings and LM layers 0–10 on cuda:0; layers 11–27, final norm and lm_head on cuda:1. Nothing offloaded to CPU or disk. Load time 0.8 min; download 1.2 min (16.1 GB to `/tmp`; `/kaggle/working` untouched at 20.9 GB free) |
| Per-GPU memory after load | cuda:0 7.05 GB; cuda:1 9.41 GB (11.44 GB transient peak during the fp32 head copy) |
| Per-GPU memory at peak (R0 / full-frame perception, about 2,770 tokens) | cuda:0 8.82 GB (5.7 GB headroom); cuda:1 11.15 GB (3.4 GB headroom) |
| Tied embeddings? D14 | `tie_word_embeddings = false` (3B: true). The same D14 path is used: fp32 final norm with an input cast, and an fp32 copy of lm_head on cuda:1; the input embedding stays fp16 (asserted). Logits are fp32 for 220 of 220 jobs |
| NaN/inf by job type (before / after retry) | 0 / 0 for every type (P_full, P_person, P_scene, R0, R2, R4) in all 880 scored passes; the retry was never triggered |
| Determinism | Within a session: max \|Δs\| = 0 (both sessions). Across sessions: max \|Δs\| = 0 over all 220 jobs; the R4(a) perceived cues are identical |
| Yes/No in top-5 tokens? | Yes, as the top two, in all 6 checks per session (3 tracks × walking/person and R0 C1). The non-Yes/No mass is ≤ 0.0004 |
| Seconds per job (mean) | P_full 8.0; R0 8.1; P_scene 4.1; P_person 0.83; R2 0.21; R4 0.21 (3B: R0 6.2, text 0.11) |
| Estimated GPU-hours, PIE test | TD3 perception (13,880) 20.7 h; TR0 (2,776) 6.2 h; TC in full (16,656, R2 plus flips) 1.0 h, or the R2 subset only (2,776) 0.16 h; TD5 (2,776) 0.16 h. **Total about 28 h** (27.2 h with the R2 subset only) |
| Estimated GPU-hours, JAAD test | Perception (4,120) 6.1 h; R0 plus phase-matched R0 (1,120) 2.5 h; R2 with flips (4,944) 0.3 h; R4 (all 12 variants, 9,888) 0.6 h. **Total about 9.5 h** |
| Sessions and accounts | About 37.5 h in all, against about 60 h a week on two accounts. The 12 h session limit forces PIE perception into at least 2 parts (3 parts of about 7 h each is safer); everything else fits in one session each. About 6–7 sessions; 1 model copy per session (one job stream), so throughput per session is about half of 3B's |
| Blockers | **None for running.** One flag (below) |

**Flag: low Yes+No mass on the signal question (scene crop).**
- **What we saw:** for 6 of 20 signal/scene passes, P(Yes) + P(No) is 0.14–0.35, and the top token is "Traffic". The median is 0.83.
- **Comparison:** every other job has mass ≥ 0.87. On 3B, signal/scene mass was ≥ 0.91 (TD3c).
- **Effect on scoring:** s = log P(Yes) − log P(No) is still defined and finite.
- **Effect on interpretation:** the 7B model often wants to answer "Traffic light …" instead of Yes/No, so for this question its s reads a smaller share of its belief.
- **Recommendation:** the 7B freeze addendum should report the mass per cue and view on the val run. Do not change the frozen prompt.
