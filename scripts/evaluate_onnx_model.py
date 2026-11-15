"""
Standalone evaluation script: loads a trained ONNX model (FP32 or INT8) and 
computes detailed metrics (Accuracy with TTA, Macro F1, Confusion Matrix, 
gate interpretability) without re-running training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
import onnxruntime as ort
from PIL import Image
import torchvision.transforms as T
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ml.features.geometric import (
    GEOMETRIC_VECTOR_DIM,
    GEOMETRIC_METRIC_NAMES,
    CANONICAL_BLENDSHAPE_KEYS,
)

GEOM_DIM = GEOMETRIC_VECTOR_DIM
NUM_CLASSES = 7
EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _mirror_feature_name(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[len("left_"):]
    if name.startswith("right_"):
        return "left_" + name[len("right_"):]
    if "Left" in name:
        return name.replace("Left", "Right")
    if "Right" in name:
        return name.replace("Right", "Left")
    return name


def _build_flip_permutation() -> np.ndarray:
    all_names = list(GEOMETRIC_METRIC_NAMES) + [f"facs_{k}" for k in CANONICAL_BLENDSHAPE_KEYS]
    assert len(all_names) == GEOM_DIM
    name_to_idx = {n: i for i, n in enumerate(all_names)}
    perm = np.arange(GEOM_DIM)
    for i, name in enumerate(all_names):
        mirrored = _mirror_feature_name(name)
        if mirrored in name_to_idx:
            perm[i] = name_to_idx[mirrored]
    return perm


GEOM_FLIP_PERMUTATION = _build_flip_permutation()


def load_validation_samples(manifest_path: Path, processed_dir: Path):
    df = pd.read_csv(manifest_path)
    crops_dir = processed_dir / "crops"
    features_dir = processed_dir / "features"

    samples = []
    for _, row in df.iterrows():
        rel_path = Path(row["path"])
        crop_path = crops_dir / rel_path
        feat_path = (features_dir / rel_path).with_suffix(".json")
        if crop_path.is_file() and feat_path.is_file():
            with open(feat_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            geom_vec = np.array(meta.get("geometric_vector", [0.0] * GEOM_DIM), dtype=np.float32)
            if geom_vec.shape[0] == GEOM_DIM:
                samples.append((crop_path, geom_vec, int(row["label"])))
    return samples


def preprocess_image(crop_path: Path) -> np.ndarray:
    img = Image.open(crop_path).convert("RGB")
    img_np = np.array(img, dtype=np.float32) / 255.0
    normalized = (img_np - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    return chw.astype(np.float32)


def compute_confusion_matrix(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, l in zip(preds, labels):
        cm[l, p] += 1
    return cm


def macro_f1_from_confusion(cm: np.ndarray) -> Tuple[float, np.ndarray]:
    num_classes = cm.shape[0]
    f1_per_class = np.zeros(num_classes)
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_per_class[c] = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return float(f1_per_class.mean()), f1_per_class


def softmax(logits: np.ndarray) -> np.ndarray:
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone ONNX model evaluation with TTA")
    parser.add_argument("--model-path", type=Path, required=True, help="Path to .onnx model")
    parser.add_argument("--val-manifest", type=Path, default=Path("data/manifests/val.csv"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--metrics-output", type=Path, default=Path("artifacts/models/final_metrics.json"))
    args = parser.parse_args()

    print(f"Loading ONNX model from: {args.model_path}")
    session = ort.InferenceSession(str(args.model_path), providers=["CPUExecutionProvider"])

    samples = load_validation_samples(args.val_manifest, args.processed_dir)
    print(f"Loaded {len(samples)} validation samples.")

    all_preds, all_labels = [], []
    all_gate_outputs = []  # placeholder - заповниться, якщо модель має gate-вихід

    output_names = [o.name for o in session.get_outputs()]
    has_visual_embedding = "visual_embedding" in output_names

    batch_size = args.batch_size
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        imgs = np.stack([preprocess_image(p) for p, _, _ in batch]).astype(np.float32)
        geoms = np.stack([g for _, g, _ in batch]).astype(np.float32)
        labels = np.array([l for _, _, l in batch], dtype=np.int64)

        # --- Оригінал ---
        outputs = session.run(None, {"input_image": imgs, "input_geom_vector": geoms})
        logits_orig = outputs[0]
        probs_orig = softmax(logits_orig)

        # --- Horizontal flip (TTA) ---
        imgs_flipped = imgs[:, :, :, ::-1].copy()
        geoms_flipped = geoms[:, GEOM_FLIP_PERMUTATION]
        outputs_flip = session.run(None, {"input_image": imgs_flipped, "input_geom_vector": geoms_flipped})
        logits_flip = outputs_flip[0]
        probs_flip = softmax(logits_flip)

        probs_avg = (probs_orig + probs_flip) / 2.0
        preds = np.argmax(probs_avg, axis=1)

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    cm = compute_confusion_matrix(all_preds, all_labels, NUM_CLASSES)
    macro_f1, f1_per_class = macro_f1_from_confusion(cm)
    accuracy = float((all_preds == all_labels).mean())

    metrics: Dict[str, Any] = {
        "model_path": str(args.model_path),
        "accuracy_with_tta": accuracy,
        "macro_f1": macro_f1,
        "f1_per_class": {EMOTION_NAMES[c]: float(f1_per_class[c]) for c in range(NUM_CLASSES)},
        "confusion_matrix": cm.tolist(),
        "total_samples_evaluated": int(len(all_labels)),
    }

    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_output, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*50}")
    print(f"Accuracy (with TTA): {accuracy*100:.2f}%")
    print(f"Macro F1: {macro_f1:.4f}")
    print("Per-class F1:")
    for name, score in metrics["f1_per_class"].items():
        print(f"  {name:10s}: {score*100:.2f}%")
    print(f"{'='*50}")
    print(f"Full metrics saved to: {args.metrics_output}")


if __name__ == "__main__":
    main()