# JEPA variants on JAAD (two-tower, agent-graph, action-conditioned): changes from the user's notebooks

Originals: `originals/*.ipynb` (unmodified, from Downloads, 11 Dec 2026). `build_kernels.py` writes `kernels/<slug>-<account>/`.
Separate from the VLM study in `../pilot/`. Accounts (user, 11 Dec): Yash's accounts only. action-conditioned on
yashdave12; two-tower and agent-graph on yashdave876. Tokens are used only through KAGGLE_API_TOKEN and never written to files.
Pushed after midnight (user: credits refresh), with retries if a push is refused.

1. **Paths cell (all three):** `DATA_ROOT` = the folder that holds `JAAD_clips` in the attached `<account>/jaad-pedestrian-crossing`,
   found by search, because the mount path differs by account. `MANIFEST_PATH` = the attached `<account>/jaad-tracks-manifest-act/tracks.csv`.
   The raw JAAD dataset has no `tracks.csv`, and the notebooks require one.
2. **tracks.csv** (`build_tracks_action.py`): identical to the Retrieval-JEPA manifest (same 116,484 rows and first 11 columns, checked
   equal), so windows and the video-level split are the same as the Retrieval-JEPA run. Plus `driver_action` = JAAD's own per-frame
   vehicle action from `annotations_vehicle` (0 stopped, 1 moving_slow, 2 moving_fast, 3 decelerating, 4 accelerating). Every row has
   one. Counts: 3: 58,343; 4: 32,953; 0: 18,849; 2: 3,577; 1: 2,762.
3. **Action-conditioned only (user decision, 11 Dec 2026: "Use all 5 JAAD classes"):** the notebook assumed 3 driver-action categories;
   JAAD has 5. `nn.Embedding(3, ...)` becomes 5, the label check becomes {0..4}, and the what-if loop runs over 5 branches. No label is grouped or invented.

Everything else is unchanged: windows, split, V-JEPA 2 extraction, autoencoder, models, losses, epochs and seeds.
Known limits (from the notebooks' own notes, not changed):
- two-tower runs with a zero ego stream, because the manifest has no `ego_motion`.
- agent-graph neighbours are only the other labelled pedestrian tracks in the manifest; there are no vehicle tracks.
