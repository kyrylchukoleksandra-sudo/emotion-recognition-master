import re
from pathlib import Path
import numpy as np

K = 7
ROOT = Path("artifacts/experiments/runs")


def f1_macro(y, p):
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float); d = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.divide(2 * tp, d, out=np.zeros_like(tp), where=d > 0).mean())


def runs(variant):
    out = []
    for d in sorted(ROOT.glob(f"{variant}_s*")):
        if re.fullmatch(rf"{re.escape(variant)}_s\d+", d.name) and (d / "preds.npz").is_file():
            out.append(np.load(d / "preds.npz"))
    return out


CONDS = ["clean", "tta", "geom_zero", "img_occlusion", "img_noise"]
sets = {v: runs(v) for v in ["full", "static", "visual_only", "v4", "v4_strong"]}
sets["ALL(full+static+visual_only)"] = sum((sets[v] for v in ("full", "static", "visual_only")), [])
print(f"{'ансамбль':32s} n  " + "  ".join(f"{c:>14s}" for c in CONDS))
for name, rs in sets.items():
    if not rs:
        continue
    y = rs[0]["labels"].astype(np.int64); row = []
    for c in CONDS:
        p = np.mean([r[f"probs_{c}"] for r in rs], axis=0).argmax(1)
        row.append(f"{(p == y).mean() * 100:5.2f}/{f1_macro(y, p) * 100:5.2f}")
    print(f"{name:32s} {len(rs)}  " + "  ".join(f"{x:>14s}" for x in row))
print("формат: Acc/MacroF1, %")

def one(v, s):
    f = ROOT / f"{v}_s{s}" / "preds.npz"
    return np.load(f) if f.is_file() else None

print("\nMIX3 (full+static+visual_only з одного seed), Acc/MacroF1 %")
for s in (41, 42, 43):
    rs = [one(v, s) for v in ("full", "static", "visual_only")]
    if any(r is None for r in rs):
        continue
    y = rs[0]["labels"].astype(np.int64); row = []
    for c in CONDS:
        p = np.mean([r[f"probs_{c}"] for r in rs], axis=0).argmax(1)
        row.append(f"{c}={(p == y).mean() * 100:.2f}/{f1_macro(y, p) * 100:.2f}")
    print(f"seed {s}: " + "  ".join(row))