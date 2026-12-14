"""Make the Kaggle copy of the user's notebook with only the changes needed to run it.
Changes are listed in CHANGES.md. The original is kept unmodified next to this file."""
import json, copy
nb = json.load(open("original_retrieval_jepa_jaad_kaggle.ipynb", encoding="utf-8"))
src = lambda c: "".join(c["source"])
cells = nb["cells"]

# Change 1: literal "\n" inside a code line (SyntaxError) -> real line break.
n_fix = 0
for c in cells:
    if c["cell_type"] == "code" and "\\ntrain_dl" in src(c):
        c["source"] = [s.replace("\\ntrain_dl", "\ntrain_dl") for s in c["source"]]
        c["source"] = "".join(c["source"]).splitlines(keepends=True); n_fix += 1
assert n_fix == 1

# Change 2: paths cell -> attached manifest dataset and fetched videos.
paths = [c for c in cells if c["cell_type"] == "code" and 'DATA_ROOT = Path("/kaggle/input/jaad-dataset")' in src(c)]
assert len(paths) == 1
s = src(paths[0])
s = s.replace('DATA_ROOT = Path("/kaggle/input/jaad-dataset")',
              'import glob\nDATA_ROOT = Path(glob.glob("/kaggle/input/**/tracks.csv", recursive=True)[0]).parent  # [CHANGED] attached dataset yashdave876/jaad-tracks-manifest')
s = s.replace("VIDEO_ROOT = DATA_ROOT", "VIDEO_ROOT = VID_DIR  # [CHANGED] JAAD MP4s fetched in the added cell above")
paths[0]["source"] = s.splitlines(keepends=True)

# Change 3: added cell (before the paths cell) that fetches the JAAD videos.
fetch = '''# [ADDED] Fetch JAAD videos: the user's JAAD.zip on Google Drive (primary);
# fallback: public Kaggle dataset christopheronyiuke/jaad-video (JAAD_clips/*.mp4).
import subprocess, zipfile, glob, shutil
from pathlib import Path
DRIVE_ID = "1gv4CqXSUczutw4xhEuPWF_YWuqg-awZ5"
VID_DIR = Path("/tmp/jaad_zip"); VID_DIR.mkdir(parents=True, exist_ok=True)
zip_path = Path("/tmp/JAAD.zip")
VIDEO_SOURCE = None
try:
    subprocess.run(["pip", "-q", "install", "-U", "gdown"], check=True)
    import gdown
    gdown.download(id=DRIVE_ID, output=str(zip_path), quiet=False)
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        print(len(names), "zip entries; first:", names[:8])
        z.extractall(VID_DIR)
    zip_path.unlink()
    n_mp4 = len(list(VID_DIR.rglob("*.mp4")))
    assert n_mp4 > 0, "no .mp4 files in JAAD.zip"
    VIDEO_SOURCE = "google_drive:JAAD.zip"
except Exception as e:
    print("Google Drive fetch failed:", repr(e))
if VIDEO_SOURCE is None:
    hits = glob.glob("/kaggle/input/**/JAAD_clips", recursive=True)
    assert hits, "no JAAD videos available"
    VID_DIR = Path(hits[0]); VIDEO_SOURCE = "kaggle:christopheronyiuke/jaad-video"
print("VIDEO_SOURCE:", VIDEO_SOURCE, "| mp4 files:", len(list(VID_DIR.rglob("*.mp4"))))
'''
fcell = {"cell_type": "code", "execution_count": None, "id": "added_fetch_videos", "metadata": {}, "outputs": [],
         "source": fetch.splitlines(keepends=True)}
cells.insert(cells.index(paths[0]), fcell)
json.dump(nb, open("kernel/retrieval-jepa-jaad.ipynb", "w", encoding="utf-8"), indent=1)
json.dump({"id": "yashdave876/retrieval-jepa-jaad", "title": "retrieval-jepa-jaad",
           "code_file": "retrieval-jepa-jaad.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": True, "enable_internet": True,
           "dataset_sources": ["yashdave876/jaad-tracks-manifest", "christopheronyiuke/jaad-video"],
           "kernel_sources": [], "competition_sources": [], "model_sources": [],
           "machine_shape": "NvidiaTeslaT4"}, open("kernel/kernel-metadata.json", "w"), indent=1)
print("built")
