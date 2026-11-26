"""
TTA stability evaluation (ONNX classifier).

Compares two inference modes:
  single : prediction from the original view only
  tta    : average softmax of the original and the horizontally mirrored view

Stability is measured under FIXED input perturbations (Gaussian noise,
brightness change, horizontal and vertical shifts). The perturbations, seed,
and TTA variant were defined before any results were seen. The same settings
are used for every evaluation set, so validation and test results are comparable.

Sets:
  val        data/manifests/val.csv             (validation; used for model selection)
  raf-db     data/manifests/test_raf-db.csv     (test)
  affectnet  data/manifests/test_affectnet.csv  (test)

Test sets must be evaluated ONCE per model. Do not change the perturbations
or the seed after seeing results.

Metrics: clean accuracy, stability, mean confidence, flip agreement,
and a per-sample exact sign test (TTA vs single).

Usage:
  ./myenv/bin/python scripts/tta_stability.py --model artifacts/models/classifier_v3.onnx --set raf-db
  ./myenv/bin/python scripts/tta_stability.py --model artifacts/models/classifier_v3.onnx --set affectnet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.stats import binomtest
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_v3 import (  # noqa: E402
    GEOM_FLIP_PERMUTATION,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MultimodalDataset,
)

PROCESSED_DIR = Path("data/processed")
MANIFEST_DIR = Path("data/manifests")
TRAIN_CSV = MANIFEST_DIR / "train.csv"
VAL_CSV = MANIFEST_DIR / "val.csv"

SETS = {
    "val": VAL_CSV,
    "raf-db": MANIFEST_DIR / "test_raf-db.csv",
    "affectnet": MANIFEST_DIR / "test_affectnet.csv",
}
# Для кожного набору — з якими наборами перетин заборонений
FORBIDDEN = {
    "val": [TRAIN_CSV],
    "raf-db": [TRAIN_CSV, VAL_CSV],
    "affectnet": [TRAIN_CSV, VAL_CSV],
}

HASH_COLS = ["file_sha256", "rgb_sha256"]
OUTPUT_DIR = Path("artifacts/eval")

# Збурення фіксовані заздалегідь
PERTURBATIONS = [
    {"name": "noise_sigma_0.05", "type": "noise", "sigma": 0.05},
    {"name": "brightness_0.8", "type": "brightness", "factor": 0.8},
    {"name": "brightness_1.2", "type": "brightness", "factor": 1.2},
    {"name": "shift_x_6px", "type": "shift", "dy": 0, "dx": 6},
    {"name": "shift_y_6px", "type": "shift", "dy": 6, "dx": 0},
]

SEED = 42
BATCH_SIZE = 32

MEAN = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)


# --------------------------------------------------------------------------------------
# Перевірка перетинів
# --------------------------------------------------------------------------------------
def _keys(csv_path: Path) -> dict[str, set[str]]:
    df = pd.read_csv(csv_path)
    keys: dict[str, set[str]] = {
        "path": set(df["path"].astype(str).str.replace("\\", "/")),
    }
    for col in HASH_COLS:
        if col in df.columns:
            keys[col] = set(df[col].dropna().astype(str))
    return keys


def check_no_overlap(eval_csv: Path, forbidden: list[Path]) -> None:
    eval_keys = _keys(eval_csv)
    for other in forbidden:
        other_keys = _keys(other)
        for col, vals in eval_keys.items():
            if col not in other_keys:
                continue
            overlap = vals & other_keys[col]
            if overlap:
                raise SystemExit(
                    f"[STOP] {eval_csv.name} перетинається з {other.name} "
                    f"за полем '{col}': {len(overlap)} зразків."
                )
    names = ", ".join(p.name for p in forbidden)
    print(f"[ok] {eval_csv.name}: перетинів з {names} немає (шляхи та хеші)")


# --------------------------------------------------------------------------------------
# Інференс
# --------------------------------------------------------------------------------------
def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def views(session: ort.InferenceSession, imgs: np.ndarray, geoms: np.ndarray):
    """Probabilities for the original and the mirrored view (NCHW input)."""
    flip_imgs = imgs[..., ::-1].copy()
    flip_geoms = geoms[:, GEOM_FLIP_PERMUTATION].copy()
    batch_imgs = np.concatenate([imgs, flip_imgs], axis=0)
    batch_geoms = np.concatenate([geoms, flip_geoms], axis=0)

    logits = session.run(
        None,
        {"input_image": batch_imgs, "input_geom_vector": batch_geoms},
    )[0]
    probs = softmax(logits)
    n = imgs.shape[0]
    return probs[:n], probs[n:]


# --------------------------------------------------------------------------------------
# Збурення (у просторі сирих пікселів [0, 1])
# --------------------------------------------------------------------------------------
def shift_reflect(x: np.ndarray, dy: int, dx: int) -> np.ndarray:
    pad = max(abs(dy), abs(dx))
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="reflect")
    h, w = x.shape[2], x.shape[3]
    y0 = pad - dy
    x0 = pad - dx
    return xp[:, :, y0:y0 + h, x0:x0 + w]


def perturb(raw: np.ndarray, pert: dict, rng: np.random.Generator) -> np.ndarray:
    kind = pert["type"]
    if kind == "noise":
        out = raw + rng.normal(0.0, pert["sigma"], size=raw.shape).astype(np.float32)
        return np.clip(out, 0.0, 1.0)
    if kind == "brightness":
        return np.clip(raw * pert["factor"], 0.0, 1.0)
    if kind == "shift":
        return shift_reflect(raw, pert["dy"], pert["dx"])
    raise ValueError(f"Невідомий тип збурення: {kind}")


# --------------------------------------------------------------------------------------
# Основна оцінка
# --------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="TTA stability evaluation")
    parser.add_argument("--model", type=Path, required=True, help="Шлях до .onnx")
    parser.add_argument("--set", dest="set_name", choices=list(SETS), default="val",
                        help="Набір для оцінки (за замовчуванням val)")
    parser.add_argument("--tag", type=str, default=None,
                        help="Назва звіту (за замовчуванням tta_stability_<set>)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if not args.model.is_file():
        raise SystemExit(f"[STOP] Не знайдено модель: {args.model}")

    eval_csv = SETS[args.set_name]
    tag = args.tag or f"tta_stability_{args.set_name}"

    print(f"[*] Модель: {args.model}")
    print(f"[*] Набір: {args.set_name} ({eval_csv.name})")
    print(f"[*] Збурення: {[p['name'] for p in PERTURBATIONS]} | seed={args.seed}")
    check_no_overlap(eval_csv, FORBIDDEN[args.set_name])

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    dataset = MultimodalDataset(eval_csv, PROCESSED_DIR, augment=False)
    n_rows = len(pd.read_csv(eval_csv))
    print(f"[*] Рядків у маніфесті: {n_rows} | Валідних зразків: {len(dataset)} | "
          f"Відкинуто: {n_rows - len(dataset)}")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    rng = np.random.default_rng(args.seed)

    k_total = len(PERTURBATIONS)
    labels_all: list[np.ndarray] = []
    clean_single: list[np.ndarray] = []
    clean_tta: list[np.ndarray] = []
    flip_agree: list[np.ndarray] = []
    stab_single = [[] for _ in range(k_total)]
    stab_tta = [[] for _ in range(k_total)]
    conf_single = [[] for _ in range(k_total)]
    conf_tta = [[] for _ in range(k_total)]

    processed = 0
    for imgs, geoms, labels in loader:
        imgs_np = imgs.numpy().astype(np.float32)
        geoms_np = geoms.numpy().astype(np.float32)
        labels_all.append(labels.numpy())

        p_o, p_f = views(session, imgs_np, geoms_np)
        cs = p_o.argmax(axis=1)
        ct = ((p_o + p_f) / 2.0).argmax(axis=1)
        clean_single.append(cs)
        clean_tta.append(ct)
        flip_agree.append(cs == p_f.argmax(axis=1))

        raw = imgs_np * STD + MEAN
        for k, pert in enumerate(PERTURBATIONS):
            raw_p = perturb(raw, pert, rng)
            norm_p = ((raw_p - MEAN) / STD).astype(np.float32)

            q_o, q_f = views(session, norm_p, geoms_np)
            q_tta = (q_o + q_f) / 2.0

            stab_single[k].append(q_o.argmax(axis=1) == cs)
            stab_tta[k].append(q_tta.argmax(axis=1) == ct)
            conf_single[k].append(q_o.max(axis=1))
            conf_tta[k].append(q_tta.max(axis=1))

        processed += imgs_np.shape[0]
        print(f"  оброблено {processed} з {len(dataset)}", end="\r")
    print()

    y = np.concatenate(labels_all)
    cs_all = np.concatenate(clean_single)
    ct_all = np.concatenate(clean_tta)
    flip_all = np.concatenate(flip_agree)

    S = np.stack([np.concatenate(x) for x in stab_single])
    T = np.stack([np.concatenate(x) for x in stab_tta])
    CS = np.stack([np.concatenate(x) for x in conf_single])
    CT = np.stack([np.concatenate(x) for x in conf_tta])

    frac_s = S.mean(axis=0)
    frac_t = T.mean(axis=0)
    diff = frac_t - frac_s
    n_tta_better = int((diff > 0).sum())
    n_single_better = int((diff < 0).sum())
    n_ties = int((diff == 0).sum())
    n_nonties = n_tta_better + n_single_better
    p_value = (
        float(binomtest(n_tta_better, n_nonties, 0.5, alternative="two-sided").pvalue)
        if n_nonties > 0 else 1.0
    )

    summary = {
        "model": str(args.model),
        "set": args.set_name,
        "eval_csv": str(eval_csv),
        "rows_in_manifest": n_rows,
        "n_samples": int(len(y)),
        "seed": args.seed,
        "perturbations": PERTURBATIONS,
        "clean_accuracy": {
            "single": float((cs_all == y).mean()),
            "tta": float((ct_all == y).mean()),
        },
        "stability": {
            "single": float(S.mean()),
            "tta": float(T.mean()),
        },
        "per_perturbation_stability": {
            PERTURBATIONS[k]["name"]: {
                "single": float(S[k].mean()),
                "tta": float(T[k].mean()),
            }
            for k in range(k_total)
        },
        "mean_confidence": {
            "single": float(CS.mean()),
            "tta": float(CT.mean()),
        },
        "flip_agreement_single": float(flip_all.mean()),
        "per_sample_sign_test": {
            "samples_more_stable_with_tta": n_tta_better,
            "samples_more_stable_single": n_single_better,
            "samples_equal": n_ties,
            "p_value_two_sided": p_value,
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / f"{tag}.json"
    npz_path = OUTPUT_DIR / f"{tag}.npz"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    np.savez(npz_path, labels=y, clean_single=cs_all, clean_tta=ct_all,
             stable_single=S, stable_tta=T, conf_single=CS, conf_tta=CT)

    print("\n" + "=" * 60)
    print(f"Набір: {args.set_name} | зразків: {len(y)}")
    print(f"Clean accuracy   single: {summary['clean_accuracy']['single']:.4f} | "
          f"tta: {summary['clean_accuracy']['tta']:.4f}")
    print(f"Stability (mean) single: {summary['stability']['single']:.4f} | "
          f"tta: {summary['stability']['tta']:.4f}")
    print(f"Mean confidence  single: {summary['mean_confidence']['single']:.4f} | "
          f"tta: {summary['mean_confidence']['tta']:.4f}")
    print(f"Flip agreement (single): {summary['flip_agreement_single']:.4f}")
    print(f"Per-sample sign test: tta more stable={n_tta_better}, "
          f"single more stable={n_single_better}, equal={n_ties}, p={p_value:.4f}")
    print("=" * 60)
    print("Per-perturbation stability:")
    for name, vals in summary["per_perturbation_stability"].items():
        print(f"  {name:20s} single={vals['single']:.4f} | tta={vals['tta']:.4f}")
    print(f"\n[*] Звіт: {json_path}")


if __name__ == "__main__":
    main()