"""Build the Kaggle kernels from src/: each kernel script = src/pidvlm.py + a header + a main file.
Usage: python build_kernels.py [--width 672] [--model qwen]"""
import argparse, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
USER = "siddheshnadkarni"
PIE_DS = "trnhuminhtr/pedestrian-intention-estimation-pie"
MODELS = {"qwen": ("qwen", "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"),
          "internvl": ("internvl", "OpenGVLab/InternVL3-2B", "899155015275a9b7338c7f4677e19c784e0e5a21")}

ap = argparse.ArgumentParser()
ap.add_argument("--width", type=int, default=672)
ap.add_argument("--model", default="qwen")
a = ap.parse_args()
common = open(os.path.join(HERE, "src", "pidvlm.py")).read()


def write(slug, title, main, header="", gpu=False, kernel_sources=(), datasets=()):
    d = os.path.join(HERE, "kernels", slug)
    os.makedirs(d, exist_ok=True)
    body = common + "\n\n" + header + "\n" + open(os.path.join(HERE, "src", main)).read()
    open(os.path.join(d, "script.py"), "w").write(body)
    meta = {"id": f"{USER}/{slug}", "title": title, "code_file": "script.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": list(datasets), "competition_sources": [], "kernel_sources": list(kernel_sources)}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("built", d)


write("pid-vlm-pilot-data", "pid-vlm-pilot-data", "data_main.py", datasets=[PIE_DS])
fam, mid, rev = MODELS[a.model]
for mode in ("smoke", "full"):
    sfx = "" if (a.width == 672 and a.model == "qwen") else f"-{a.model}-w{a.width}"
    hdr = f'MODE = "{mode}"\nWIDTH = {a.width}\nFAMILY = "{fam}"\nIVL_SIZE = 448\nMODEL_ID = "{mid}"\nMODEL_REV = "{rev}"\nDETERMINISM_N = 10\n'
    write(f"pid-vlm-pilot-{mode}{sfx}", f"pid-vlm-pilot-{mode}{sfx}", "score_main.py", header=hdr, gpu=True,
          kernel_sources=[f"{USER}/pid-vlm-pilot-data"])
