# Deviations: matched timing audit (prefix MT)

| ID | What | Why |
|---|---|---|
| MT-01 | Only Qwen2.5-VL-3B was scored; Qwen-7B, InternVL3-2B and InternVL3-8B are BLOCKED (no PIE hidden-state caches). | Extraction needs a Kaggle GPU run and an authorised account; none was given for this task. |
| MT-02 | Selection/final jobs run with 2 joblib workers (prereg said up to 4). | 4 workers hit MemoryError / torch DLL init failures on this memory-limited machine; results are unaffected (per-job seeds). |
| MT-03 | `select_sources.py` loads only the arrays a job needs. | Memory fix; no change to what is selected. |
| MT-04 | Tracks 694 = 497 non-crossers + 197 crossers; PM re-sampled windows number 494 (not 497). | 3 non-crossers keep their original window; reconciled in V1. Re-sampled windows contain no crossers, so subgroup AUCs are only defined on the 200 unchanged windows. |
| MT-05 | Extraction for 7B/InternVL uses the `scene` view for the signal pass, not the checkpoint's frozen best view (`full`). | Keeps inputs identical across the four checkpoints (the 3B cache uses person + scene). |
| MT-06 | Extraction runs on Kaggle GPU (own account only), new kernels `pid-vlm-mt-*`. | Features were not cached for 7B/InternVL (checked on the own account, 14 Dec 2026). |
