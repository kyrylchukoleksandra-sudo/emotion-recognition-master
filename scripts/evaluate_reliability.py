"""
Reliability evaluation script: tests how much the accuracy drops 
when the geometric vector is completely missing (zeroed out).
This proves the robustness of the Gated Multimodal Fusion.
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

GEOM_DIM = 61
NUM_CLASSES = 7
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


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
            samples.append((crop_path, int(row["label"])))
    return samples


def preprocess_image(crop_path: Path) -> np.ndarray:
    img = Image.open(crop_path).convert("RGB")
    img_np = np.array(img, dtype=np.float32) / 255.0
    normalized = (img_np - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    return chw.astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, default=Path("data/manifests/val.csv"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    session = ort.InferenceSession(str(args.model_path), providers=["CPUExecutionProvider"])
    samples = load_validation_samples(args.val_manifest, args.processed_dir)

    all_preds, all_labels = [], []
    batch_size = args.batch_size

    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        imgs = np.stack([preprocess_image(p) for p, _ in batch]).astype(np.float32)
        
        # КРИТИЧНИЙ МОМЕНТ: Примусово занулюємо геометричний вектор!
        # Імітуємо ситуацію, коли MediaPipe не зміг знайти обличчя.
        geoms_zero = np.zeros((len(batch), GEOM_DIM), dtype=np.float32)
        
        labels = np.array([l for _, l in batch], dtype=np.int64)

        outputs = session.run(None, {"input_image": imgs, "input_geom_vector": geoms_zero})
        probs = softmax(outputs[0])
        preds = np.argmax(probs, axis=1)

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = float((all_preds == all_labels).mean())

    print(f"\n{'='*50}")
    print(f"RELIABILITY TEST RESULT (Geometric Vector = All Zeros)")
    print(f"Accuracy: {accuracy*100:.2f}%")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()