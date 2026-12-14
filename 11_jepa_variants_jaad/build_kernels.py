"""Kaggle copies of the user's three JEPA-variant notebooks (originals in originals/, unmodified).
Changes are listed in CHANGES.md. Usage: python build_kernels.py   (writes kernels/<slug>/)"""
import json, re
ACC = {"action_conditioned": "yashdave12", "two_tower": "yashdave876", "agent_graph": "yashdave876"}
src = lambda c: "".join(c["source"])
OLD = 'DATA_ROOT = Path("/kaggle/input/datasets/yashdave12/jaad-pedestrian-crossing/JAAD")\nMANIFEST_PATH = DATA_ROOT / "tracks.csv"  # change if your manifest is elsewhere'
NEW = ('import glob  # [CHANGED] mount paths found by search (attached datasets: <account>/jaad-pedestrian-crossing, <account>/jaad-tracks-manifest-act)\n'
       'DATA_ROOT = Path(sorted(glob.glob("/kaggle/input/**/JAAD_clips", recursive=True), key=len)[0]).parent\n'
       'MANIFEST_PATH = Path(glob.glob("/kaggle/input/**/tracks.csv", recursive=True)[0])  # [CHANGED] = Retrieval-JEPA tracks.csv + driver_action')
for name, user in ACC.items():
    nb = json.load(open(f"originals/{name}_jepa_jaad_kaggle.ipynb", encoding="utf-8"))
    n = 0
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        s = src(c)
        if OLD in s:
            s = s.replace(OLD, NEW); n += 1
        if name == "action_conditioned":               # [CHANGED] JAAD has 5 driver actions (user decision 11 Dec)
            s = s.replace('three JAAD driver-action categories, encoded 0/1/2', 'JAAD driver actions, encoded 0-4')
            s = s.replace('.issubset({0,1,2})', '.issubset({0,1,2,3,4})')
            s = s.replace('self.action=nn.Embedding(3,d_model)', 'self.action=nn.Embedding(5,d_model)')
            s = s.replace('for a in range(3):', 'for a in range(5):')
        c["source"] = s.splitlines(keepends=True)
    assert n == 1, name
    code = "\n".join(src(c) for c in nb["cells"] if c["cell_type"] == "code")
    if name == "action_conditioned":
        assert "Embedding(5" in code and "range(5)" in code and "{0,1,2,3,4}" in code
    py = "\n".join(("pass  # " + l) if l.lstrip().startswith(("!", "%")) else l for l in code.splitlines())
    compile(py, name, "exec")
    slug = name.replace("_", "-") + "-jepa-jaad"
    import os; d = f"kernels/{slug}-{user}"; os.makedirs(d, exist_ok=True)
    json.dump(nb, open(f"{d}/{slug}.ipynb", "w", encoding="utf-8"), indent=1)
    json.dump({"id": f"{user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
               "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "dataset_sources": [f"{user}/jaad-pedestrian-crossing", f"{user}/jaad-tracks-manifest-act"],
               "kernel_sources": [], "competition_sources": [], "model_sources": [],
               "machine_shape": "NvidiaTeslaT4"}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("built", d)
