import re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
from analyze_experiments import mcnemar

ROOT = Path("artifacts/experiments/runs")


def load(v):
    out = {}
    for d in sorted(ROOT.glob(f"{v}_s*")):
        m = re.fullmatch(rf"{re.escape(v)}_s(\d+)", d.name)
        if m and (d / "preds.npz").is_file():
            out[int(m.group(1))] = np.load(d / "preds.npz")
    return out


def compare(a, b, ca="clean", cb="clean"):
    A, B = load(a), load(b); rows = []
    for s in sorted(set(A) & set(B)):
        y = A[s]["labels"]
        pa = A[s][f"probs_{ca}"].argmax(1) == y; pb = B[s][f"probs_{cb}"].argmax(1) == y
        rows.append((s, (pa.mean() - pb.mean()) * 100, mcnemar(pa, pb)))
    if rows:
        print(f"{a}[{ca}] vs {b}[{cb}]: " + " | ".join(f"s{s}: Δ{d:+.2f} п.п., p={p:.3f}" for s, d, p in rows)
              + f" | середнє Δ {np.mean([r[1] for r in rows]):+.2f}")


for a, b, ca, cb in [("v4", "visual_only", "clean", "clean"), ("v4", "full", "clean", "clean"),
                     ("v4", "static", "clean", "clean"), ("v4", "visual_only", "geom_zero", "clean"),
                     ("v4", "full", "geom_zero", "geom_zero"), ("v4", "visual_only", "img_occlusion", "img_occlusion"),
                     ("v4", "visual_only", "img_noise", "img_noise"), ("v4_strong", "v4", "clean", "clean")]:
    compare(a, b, ca, cb)

import sys; sys.path.insert(0, "scripts")
import numpy as np, onnxruntime as ort
from collections import Counter
import overnight_experiments as oe

test = oe.load_samples(oe.Path("data/manifests/val.csv"), oe.Path("data/processed"))
print(Counter(s.dataset for s in test[:500]))
ds = oe.MMDataset(test, False)
sess = ort.InferenceSession("artifacts/models/classifier_v4_s41.onnx", providers=["CPUExecutionProvider"])
ok = {"clean": 0, "zero": 0}; n = 500
for i in range(n):
    x, g, y = ds[i]; xi, gi = x.numpy()[None], g.numpy()[None]
    ok["clean"] += int(sess.run(["logits"], {"input_image": xi, "input_geom_vector": gi})[0].argmax(1)[0] == y)
    ok["zero"] += int(sess.run(["logits"], {"input_image": xi, "input_geom_vector": np.zeros_like(gi)})[0].argmax(1)[0] == y)
print({k: v / n for k, v in ok.items()})