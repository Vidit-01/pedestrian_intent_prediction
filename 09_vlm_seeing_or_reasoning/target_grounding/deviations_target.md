# Deviations: target-grounding feasibility (prefix TG)

| ID | What | Why |
|---|---|---|
| TG-01 | Parameter counts in the prereg (8,449 / 8,513) were arithmetic errors; the head Linear(d,64)-ReLU-Dropout-Linear(64,1) has d*64+64+64+1 parameters = **8,321** (d=128, baseline) and **8,385** (d=129, augmented and oracle). The 64-parameter difference is unchanged. | Found when `select_crossing.py` printed the counts, before any test feature was read. Architecture, grid and rules are as frozen. |
| TG-02 | Selection and final runs use 4 joblib workers instead of 8. | Windows 'paging file too small' error loading torch in 8 workers; no effect on results (seeded, single-thread per run). |
