import numpy as np
VL = [4, 9, 14, 18, 23, 27]
def feat(d, name):
    if name.startswith("Q@"): return d["q"][:, VL.index(int(name[2:]))]
    if name == "ENC": return d["person"][:, 0]
    return d["person"][:, 1 + VL.index(int(name.split("@")[1]))]
def decide_with(pipe, d):
    X = feat(d, pipe["src"]); return pipe["model"].decision_function(pipe["pca"].transform(pipe["sc"].transform(X)))
