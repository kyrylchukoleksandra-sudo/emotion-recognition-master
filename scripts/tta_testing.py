"""
Evaluation of the exported ONNX classifier (FP32 / INT8).

Sets:
  val         data/manifests/val.csv                 (validation, used for model selection)
  raf-db      data/manifests/test_raf-db.csv         (test)
  affectnet   data/manifests/test_affectnet.csv      (test)

Checks:
  - no overlap between the evaluated set and train/val (by path and by file/rgb sha256)
  - label consistency (crosstab of source label vs. `label` column)
  - reports dropped samples (rows without features/crops)

Options:
  --tta            average softmax of original and mirrored input
                   (mirror image + geometric vector permutation)
  --zero-geometry  zero the geometric vector (detector-failure simulation)
  --sets           which sets to evaluate (default: test sets)

Output: console report + artifacts/eval/<tag>.json

Usage:
  python scripts/tta_testing.py --model artifacts/models/classifier_v3.onnx --tag v3_val --sets val
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_v3 import (  # noqa: E402
    EMOTION_NAMES,
    GEOM_FLIP_PERMUTATION,
    NUM_CLASSES,
    MultimodalDataset,
)

PROCESSED_DIR = Path("data/processed")
MANIFEST_DIR = Path("data/manifests")
TEST_SETS = {
    "raf-db": MANIFEST_DIR / "test_raf-db.csv",
    "affectnet": MANIFEST_DIR / "test_affectnet.csv",
}
ALL_SETS = {
    "val": MANIFEST_DIR / "val.csv",
    **TEST_SETS,
}
FORBIDDEN_OVERLAP = [
    MANIFEST_DIR / "train.csv",
    MANIFEST_DIR / "val.csv",
]
HASH_COLS = ["file_sha256", "rgb_sha256"]
OUTPUT_DIR = Path("artifacts/eval")
BATCH_SIZE = 32


# --------------------------------------------------------------------------------------
# Перевірки даних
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


def check_no_leakage(eval_csv: Path) -> None:
    eval_keys = _keys(eval_csv)
    for other in FORBIDDEN_OVERLAP:
        if other == eval_csv:
            # Сам val не перевіряємо проти себе; train і val перевіряються окремо
            continue
        other_keys = _keys(other)
        for col, eval_vals in eval_keys.items():
            if col not in other_keys:
                continue
            overlap = eval_vals & other_keys[col]
            if overlap:
                raise SystemExit(
                    f"[STOP] {eval_csv.name} перетинається з {other.name} "
                    f"за полем '{col}': {len(overlap)} зразків. Оцінка некоректна."
                )
    print(f"[ok] {eval_csv.name}: перетинів з train/val немає (шляхи та хеші)")


def check_label_consistency(csv_path: Path) -> None:
    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        raise SystemExit(f"[STOP] У {csv_path.name} немає колонки 'label'.")

    source_col = "emotion" if "emotion" in df.columns else "source_class"
    if source_col not in df.columns:
        print(f"[warn] {csv_path.name}: немає колонки джерельної мітки, перевірка пропущена.")
        return

    print(f"\n[label check] {csv_path.name}: {source_col} vs label")
    print(pd.crosstab(df[source_col], df["label"]))

    # Кожне джерельне значення має відповідати рівно одній мітці
    labels_per_source = df.groupby(source_col)["label"].nunique()
    bad = labels_per_source[labels_per_source > 1]
    if len(bad) > 0:
        raise SystemExit(
            f"[STOP] У {csv_path.name} деякі значення {source_col} мають кілька міток: "
            f"{list(bad.index)}. Перевірте label_mapping.json."
        )

    invalid = set(df["label"].unique()) - set(range(NUM_CLASSES))
    if invalid:
        raise SystemExit(
            f"[STOP] У {csv_path.name} є мітки поза діапазоном 0..{NUM_CLASSES - 1}: {invalid}"
        )


# --------------------------------------------------------------------------------------
# Інференс
# --------------------------------------------------------------------------------------
def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def predict_probs(
    session: ort.InferenceSession,
    imgs: np.ndarray,
    geoms: np.ndarray,
    use_tta: bool,
) -> np.ndarray:
    if use_tta:
        # Формат NCHW: вісь ширини — остання
        imgs_flip = imgs[..., ::-1].copy()
        geoms_flip = geoms[:, GEOM_FLIP_PERMUTATION].copy()
        batch_imgs = np.concatenate([imgs, imgs_flip], axis=0)
        batch_geoms = np.concatenate([geoms, geoms_flip], axis=0)

        logits = session.run(
            None,
            {"input_image": batch_imgs, "input_geom_vector": batch_geoms},
        )[0]

        n = imgs.shape[0]
        return (softmax(logits[:n]) + softmax(logits[n:])) / 2.0

    logits = session.run(
        None,
        {"input_image": imgs, "input_geom_vector": geoms},
    )[0]
    return softmax(logits)


# --------------------------------------------------------------------------------------
# Оцінка
# --------------------------------------------------------------------------------------
def evaluate_set(
    session: ort.InferenceSession,
    name: str,
    csv_path: Path,
    use_tta: bool,
    zero_geometry: bool,
) -> dict:
    check_no_leakage(csv_path)
    check_label_consistency(csv_path)

    n_rows = len(pd.read_csv(csv_path))
    dataset = MultimodalDataset(csv_path, PROCESSED_DIR, augment=False)
    n_valid = len(dataset)
    if n_valid == 0:
        raise SystemExit(f"[STOP] У '{name}' немає жодного валідного зразка.")

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    probs_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    for imgs, geoms, labels in loader:
        imgs_np = imgs.numpy().astype(np.float32)
        geoms_np = geoms.numpy().astype(np.float32)
        if zero_geometry:
            geoms_np = np.zeros_like(geoms_np)
        probs_all.append(predict_probs(session, imgs_np, geoms_np, use_tta))
        labels_all.append(labels.numpy())

    probs = np.concatenate(probs_all, axis=0)
    y_true = np.concatenate(labels_all, axis=0)
    y_pred = probs.argmax(axis=1)

    labels_idx = list(range(NUM_CLASSES))
    f1_per_class = f1_score(y_true, y_pred, labels=labels_idx, average=None, zero_division=0)
    recall_per_class = []
    for c in labels_idx:
        mask = y_true == c
        recall_per_class.append(float((y_pred[mask] == c).mean()) if mask.any() else 0.0)

    print(f"\n=== {name} ===")
    print(
        f"Рядків у маніфесті: {n_rows} | Валідних зразків: {n_valid} | "
        f"Відкинуто: {n_rows - n_valid}"
    )
    print(classification_report(
        y_true, y_pred, labels=labels_idx, target_names=EMOTION_NAMES,
        digits=4, zero_division=0,
    ))

    return {
        "rows_in_manifest": n_rows,
        "valid_samples": n_valid,
        "dropped_samples": n_rows - n_valid,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels_idx, average="macro", zero_division=0)),
        "per_class_f1": {EMOTION_NAMES[i]: float(v) for i, v in enumerate(f1_per_class)},
        "per_class_recall": {EMOTION_NAMES[i]: v for i, v in enumerate(recall_per_class)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels_idx).tolist(),
        "classes": EMOTION_NAMES,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation of ONNX emotion classifier")
    parser.add_argument("--model", type=Path, required=True, help="Шлях до .onnx (FP32 або INT8)")
    parser.add_argument("--tag", type=str, required=True, help="Назва звіту, напр. v3_val")
    parser.add_argument("--tta", action="store_true", help="Увімкнути TTA (відзеркалення)")
    parser.add_argument("--zero-geometry", action="store_true", help="Занулити геометричний вектор")
    parser.add_argument(
        "--sets", nargs="+", default=list(TEST_SETS), choices=list(ALL_SETS),
        help="Набори для оцінки (за замовчуванням тестові: raf-db, affectnet)",
    )
    args = parser.parse_args()

    if not args.model.is_file():
        raise SystemExit(f"[STOP] Не знайдено модель: {args.model}")

    print(f"[*] Модель: {args.model} | TTA={args.tta} | zero_geometry={args.zero_geometry}")
    print(f"[*] Набори: {args.sets}")
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])

    report: dict = {
        "model": str(args.model),
        "tta": args.tta,
        "zero_geometry": args.zero_geometry,
        "sets": {},
    }
    for name in args.sets:
        report["sets"][name] = evaluate_set(
            session, name, ALL_SETS[name], args.tta, args.zero_geometry
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{args.tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[*] Звіт збережено: {out_path}")


if __name__ == "__main__":
    main()