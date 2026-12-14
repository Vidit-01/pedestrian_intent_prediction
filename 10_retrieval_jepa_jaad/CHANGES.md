# Retrieval-JEPA on JAAD: changes from the user's notebook

The original is `original_retrieval_jepa_jaad_kaggle.ipynb` (unmodified). `build_kernel.py` makes `kernel/retrieval-jepa-jaad.ipynb`.
Separate from the VLM study in `../pilot/`. Kaggle account: yashdave876 (token used only via the KAGGLE_API_TOKEN env var, only for this notebook).

1. **Bug fix:** the predictor-training cell had a literal `\n` inside a code line (`...len(train_samples))\ntrain_dl = ...`), a SyntaxError. Split into two lines. No logic change.
2. **Paths cell:** `DATA_ROOT` = folder of the attached `tracks.csv` (dataset `yashdave876/jaad-tracks-manifest`); `VIDEO_ROOT` = fetched videos.
3. **Added cell before the paths cell:** downloads the user's `JAAD.zip` from Google Drive (id 1gv4CqXSUczutw4xhEuPWF_YWuqg-awZ5) with gdown and unzips it to /tmp. If that fails, it uses the public Kaggle dataset `christopheronyiuke/jaad-video` (`JAAD_clips/*.mp4`). It prints `VIDEO_SOURCE`.

Everything else (window building, video-level split, V-JEPA 2 ViT-L, autoencoder, predictor, losses, retrieval, hyperparameters) is unchanged.

## tracks.csv (built by `build_tracks.py`)
- Source: JAAD annotations through the official interface `jaad_data.py` (`generate_database`), not hand-parsed XML.
- One row per pedestrian per annotated frame; frame indices 0-based as in JAAD.
- `cross` = track-level `attributes['crossing']`. Pedestrians with crossing = -1 (no behaviour annotation / irrelevant) are dropped (2,200), as the official JAAD generator does, so unknown labels never become class 0.
- Result: 346 videos listed, 586 labelled tracks in 296 videos (495 crossing, 91 not crossing), 116,484 rows; 574 tracks have >= 46 frames.
- Extra columns `occlusion`, `width`, `height` are not used by the notebook.
