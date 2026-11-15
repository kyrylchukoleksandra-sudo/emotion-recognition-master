"""
ONNX Model Evaluation and Detailed Classification Report Script.
Loads the exported classifier_v3.onnx model, runs inference on the validation set,
and prints per-class metrics, Macro F1, and Confusion Matrix.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_v3 import (
    MultimodalDataset,
    EMOTION_NAMES,
    GEOM_DIM,
    NUM_CLASSES,
)

def evaluate_onnx_model() -> None:
    onnx_path = Path("artifacts/models/classifier_v3.onnx")
    if not onnx_path.is_file():
        print(f"[Помилка] Не знайдено ONNX файл моделі: {onnx_path}")
        return

    print(f"[*] Завантаження ONNX моделі з: {onnx_path}")
    # Використовуємо CPU для інференсу ONNX (або CUDA/CoreML при наявності провайдерів)
    providers = ['CPUExecutionProvider']
    ort_session = ort.InferenceSession(str(onnx_path), providers=providers)

    # Завантаження валідаційного датасету
    val_manifest = Path("data/manifests/val.csv")
    processed_dir = Path("data/processed")
    
    if not val_manifest.is_file():
        print(f"[Помилка] Не знайдено файл маніфесту: {val_manifest}")
        return

    val_dataset = MultimodalDataset(val_manifest, processed_dir, augment=False)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    print(f"[*] Валідаційний набір успішно завантажено. Кількість зразків: {len(val_dataset)}")

    all_preds = []
    all_labels = []

    print("[*] Запуск інференсу через ONNX Runtime...")
    for imgs, geoms, labels in val_loader:
        # ONNX очікує numpy масиви типа float32
        ort_inputs = {
            "input_image": imgs.numpy().astype(np.float32),
            "input_geom_vector": geoms.numpy().astype(np.float32)
        }
        
        # Виконання моделі
        ort_outs = ort_session.run(None, ort_inputs)
        logits = ort_outs[0]  # перший вихід - logits

        preds = np.argmax(logits, axis=1)
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = float((all_preds == all_labels).mean())
    print(f"\n==============================================")
    print(f" ЗАГАЛЬНА ТОЧНІСТЬ (ONNX Accuracy): {accuracy * 100:.2f}%")
    print(f"==============================================")

    print("\n Детальний звіт по емоціях (Classification Report):")
    report = classification_report(
        all_labels, 
        all_preds, 
        target_names=EMOTION_NAMES, 
        digits=4,
        zero_division=0
    )
    print(report)

    print("\n Матриця плутанини (Confusion Matrix):")
    cm = confusion_matrix(all_labels, all_preds)
    print(cm)

    report_output = Path("artifacts/models/onnx_evaluation_report.json")
    report_dict = {
        "accuracy": accuracy,
        "confusion_matrix": cm.tolist(),
        "classes": EMOTION_NAMES
    }
    with open(report_output, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2, ensure_ascii=False)
    print(f"\n[*] Звіт успішно збережено у: {report_output}")

if __name__ == "__main__":
    evaluate_onnx_model()