# Stage 2b: ego-vehicle speed as a 5th confound (2026-12-04)

- Command: `PYTHONPATH=code python code/pie_stage0b_speed.py --out runs/2026-12-04_stage0b_speed --stage0 runs/2026-12-04_stage0` (CPU, 24 s).
- Inputs:
  - PIE `annotations_vehicle` (OBD_speed) and `annotations_attributes`, from `Final/pilot/data_pie/repo/annotations/`; train and val rows only.
  - Stage 0 `val_grads.npz`, and block-8 tokens via `pie_stage0.load_tv()`.
- Outputs:
  - `speed_confound.json`: all decompositions, with bootstrap CIs.
  - `meta_speed.csv`: the Stage 0 meta plus speed_obs, speed_full and speed_anchor in km/h, with binary versions.
  - `fields5_train.npz`: the 5-confound β_c and β_z.
  - `log_speed.txt`.
- Results and verdicts: `PREREG.md`, Stage 2b.
