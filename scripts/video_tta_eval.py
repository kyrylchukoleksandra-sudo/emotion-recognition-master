"""
Temporal evaluation of TTA on recorded videos (the same pipeline as the app).

Each video is named after the emotion the person performed (angry.mov, happy.mov, ...).
That name is used as the frame-level label for the performer's track (the face
with the most sampled frames in the video). Other tracks are not labeled.

For every sampled frame, the classifier is run TWICE on identical inputs:
  single : original view only
  tta    : average softmax of original and horizontally mirrored view

Metrics:
  - flicker rate per track: share of consecutive sampled frames where the
    predicted class changes (lower = more stable over time)
  - sign test over tracks: TTA vs single flicker
  - accuracy on performer frames (single vs TTA)
  - prediction distribution (checks for collapse to one class)

Output: artifacts/eval/video_tta_<tag>.json and video_tta_<tag>_frames.csv

Usage:
  ./myenv/bin/python scripts/video_tta_eval.py --model artifacts/models/classifier_v3.onnx \
      --videos video/*.mov --tag v3_video
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.stats import binomtest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings  # noqa: E402
from backend.app.ml.features.geometric import (  # noqa: E402
    CANONICAL_BLENDSHAPE_KEYS,
    GEOMETRIC_METRIC_NAMES,
    extract_geometric_features,
)
from backend.app.ml.inference.predictor import EmotionPredictor  # noqa: E402
from backend.app.ml.landmarks.detector import FaceLandmarkDetector  # noqa: E402
from backend.app.ml.preprocessing.image import preprocess_camera_face  # noqa: E402
from backend.app.ml.tracking.tracker import FaceTracker  # noqa: E402

OUTPUT_DIR = Path("artifacts/eval")
EMOTIONS = EmotionPredictor.EMOTIONS
MEAN = np.array(EmotionPredictor.IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
STD = np.array(EmotionPredictor.IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

# Назва файлу -> мітка класу (з урахуванням опечатки "suprise")
FILENAME_TO_EMOTION = {
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "sad": "sad",
    "surprise": "surprise",
    "suprise": "surprise",
    "neutral": "neutral",
}


# --------------------------------------------------------------------------------------
# Перестановка геометричних ознак для дзеркального відображення (як у тренуванні)
# --------------------------------------------------------------------------------------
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


def build_flip_permutation() -> np.ndarray:
    all_names = list(GEOMETRIC_METRIC_NAMES) + [f"facs_{k}" for k in CANONICAL_BLENDSHAPE_KEYS]
    name_to_idx = {n: i for i, n in enumerate(all_names)}
    perm = np.arange(len(all_names))
    for i, name in enumerate(all_names):
        mirrored = _mirror_feature_name(name)
        if mirrored in name_to_idx:
            perm[i] = name_to_idx[mirrored]
    return perm


GEOM_FLIP_PERMUTATION = build_flip_permutation()


# --------------------------------------------------------------------------------------
# Інференс
# --------------------------------------------------------------------------------------
def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def to_tensor(img: np.ndarray) -> np.ndarray:
    """Та сама нормалізація, що в EmotionPredictor.predict. Повертає (1, 3, H, W)."""
    x = img.astype(np.float32)
    if x.max() > 1.0:
        x = x / 255.0
    x = (x - MEAN) / STD
    return np.transpose(x, (2, 0, 1))[np.newaxis, ...].astype(np.float32)


def predict_both(session: ort.InferenceSession, x: np.ndarray, g: np.ndarray):
    """Single view і TTA з одного виклику моделі на однакових входах."""
    x_flip = x[..., ::-1].copy()
    g_flip = g[:, GEOM_FLIP_PERMUTATION].copy()
    imgs = np.concatenate([x, x_flip], axis=0)
    geoms = np.concatenate([g, g_flip], axis=0)
    logits = session.run(None, {"input_image": imgs, "input_geom_vector": geoms})[0]
    p = softmax(logits)
    p_single = p[0]
    p_tta = (p[0] + p[1]) / 2.0
    return p_single, p_tta


# --------------------------------------------------------------------------------------
# Обробка відео (та сама логіка, що в ендпоінті /video)
# --------------------------------------------------------------------------------------
def process_video(video_path: Path, session, predictor: EmotionPredictor, sanity: dict) -> list[dict]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"[STOP] Не вдалося відкрити відео: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_skip = max(1, int(fps / 2))
    tracker = FaceTracker(max_disappeared=45, max_distance=400)

    records: list[dict] = []
    frame_count = 0

    with FaceLandmarkDetector(model_path=settings.FACE_LANDMARKER_PATH, num_faces=10) as detector:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            if frame_count % frame_skip != 0:
                continue

            timestamp = round(frame_count / fps, 2)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            try:
                faces = detector.process_frame_multi(rgb, target_size=(224, 224))
            except Exception:
                continue

            current = []
            for fr in faces or []:
                x, y, w, h = fr.bounding_box
                feat = extract_geometric_features(
                    landmarks_norm=fr.landmarks_normalized,
                    blendshapes=fr.blendshapes,
                )
                current.append({
                    "face_res": fr,
                    "center": np.array([x + w / 2, y + h / 2]),
                    "vector": feat.feature_vector,
                    "bbox": [x, y, w, h],
                })

            assigned = tracker.update(rgb, current)
            for face_id, curr in assigned:
                pre = preprocess_camera_face(curr["face_res"].aligned_face, color_order="RGB")
                x_t = to_tensor(pre.image)
                g = curr["vector"].astype(np.float32).reshape(1, -1)

                p_single, p_tta = predict_both(session, x_t, g)

                # Перевірка: single view має збігатися з EmotionPredictor.predict
                if not sanity["done"]:
                    ref = predictor.predict(face_image=pre.image, geom_vector=curr["vector"])
                    ref_probs = np.array([ref.probabilities[e] for e in EMOTIONS])
                    max_diff = float(np.abs(ref_probs - p_single).max())
                    sanity.update(done=True, max_diff=max_diff)
                    if max_diff > 1e-3:
                        raise SystemExit(
                            f"[STOP] Single view не збігається з predictor.predict "
                            f"(max diff={max_diff:.6f}). Перевірте нормалізацію."
                        )
                    print(f"[ok] Single view збігається з predictor.predict (max diff={max_diff:.2e})")

                records.append({
                    "video": video_path.name,
                    "face_id": int(face_id),
                    "timestamp_sec": timestamp,
                    "pred_single": EMOTIONS[int(p_single.argmax())],
                    "pred_tta": EMOTIONS[int(p_tta.argmax())],
                    "conf_single": float(p_single.max()),
                    "conf_tta": float(p_tta.max()),
                })

    cap.release()
    n_faces = len({r["face_id"] for r in records})
    print(f"[*] {video_path.name}: кадрів у вибірці {frame_count // frame_skip}, "
          f"записів з обличчями {len(records)}, треків {n_faces}")
    return records


# --------------------------------------------------------------------------------------
# Мітки та метрики
# --------------------------------------------------------------------------------------
def label_from_filename(video_name: str) -> str | None:
    stem = Path(video_name).stem.lower()
    return FILENAME_TO_EMOTION.get(stem)


def assign_performer_labels(records: list[dict]) -> dict[tuple[str, int], str]:
    """Для кожного відео: мітка з назви файлу застосовується до треку з найбільшою кількістю кадрів."""
    counts: dict[tuple[str, int], int] = defaultdict(int)
    for r in records:
        counts[(r["video"], r["face_id"])] += 1

    labels: dict[tuple[str, int], str] = {}
    videos = {r["video"] for r in records}
    for video in videos:
        label = label_from_filename(video)
        if label is None:
            print(f"[warn] {video}: не вдалося визначити емоцію з назви, відео без мітки")
            continue
        tracks = [(key, n) for key, n in counts.items() if key[0] == video]
        if not tracks:
            continue
        performer = max(tracks, key=lambda kv: kv[1])[0]
        labels[performer] = label
        print(f"[label] {video}: мітка '{label}' для треку face_id={performer[1]} "
              f"({counts[performer]} кадрів)")
    return labels


def flicker(seq: list[str]) -> float | None:
    if len(seq) < 2:
        return None
    changes = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    return changes / (len(seq) - 1)


def summarize(records: list[dict], labels: dict[tuple[str, int], str]) -> dict:
    tracks: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in records:
        tracks[(r["video"], r["face_id"])].append(r)

    per_track = []
    for key, rows in tracks.items():
        f_s = flicker([r["pred_single"] for r in rows])
        f_t = flicker([r["pred_tta"] for r in rows])
        if f_s is None or f_t is None:
            continue
        per_track.append({
            "video": key[0], "face_id": key[1], "frames": len(rows),
            "label": labels.get(key),
            "flicker_single": f_s, "flicker_tta": f_t,
        })

    tta_lower = sum(1 for t in per_track if t["flicker_tta"] < t["flicker_single"])
    tta_higher = sum(1 for t in per_track if t["flicker_tta"] > t["flicker_single"])
    ties = sum(1 for t in per_track if t["flicker_tta"] == t["flicker_single"])
    n_nonties = tta_lower + tta_higher
    p_value = (
        float(binomtest(tta_lower, n_nonties, 0.5, alternative="two-sided").pvalue)
        if n_nonties > 0 else 1.0
    )

    performer_recs = [r for r in records if (r["video"], r["face_id"]) in labels]
    performer = {}
    if performer_recs:
        true = [labels[(r["video"], r["face_id"])] for r in performer_recs]
        performer = {
            "frames": len(performer_recs),
            "accuracy_single": float(np.mean([r["pred_single"] == t for r, t in zip(performer_recs, true)])),
            "accuracy_tta": float(np.mean([r["pred_tta"] == t for r, t in zip(performer_recs, true)])),
        }

    dist_single: dict[str, int] = defaultdict(int)
    dist_tta: dict[str, int] = defaultdict(int)
    for r in records:
        dist_single[r["pred_single"]] += 1
        dist_tta[r["pred_tta"]] += 1

    mean_f_s = float(np.mean([t["flicker_single"] for t in per_track])) if per_track else None
    mean_f_t = float(np.mean([t["flicker_tta"] for t in per_track])) if per_track else None

    return {
        "n_records": len(records),
        "n_tracks_with_2plus_frames": len(per_track),
        "mean_flicker_single": mean_f_s,
        "mean_flicker_tta": mean_f_t,
        "sign_test": {
            "tracks_tta_less_flicker": tta_lower,
            "tracks_tta_more_flicker": tta_higher,
            "tracks_equal": ties,
            "p_value_two_sided": p_value,
        },
        "performer_accuracy": performer,
        "prediction_distribution_single": dict(dist_single),
        "prediction_distribution_tta": dict(dist_tta),
        "per_track": per_track,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Video TTA temporal evaluation")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--videos", type=Path, nargs="+", required=True,
                        help="Відеофайли (назва файлу = виконувана емоція)")
    parser.add_argument("--tag", type=str, default="video_tta")
    args = parser.parse_args()

    if not args.model.is_file():
        raise SystemExit(f"[STOP] Не знайдено модель: {args.model}")
    for v in args.videos:
        if not v.is_file():
            raise SystemExit(f"[STOP] Не знайдено відео: {v}")

    print(f"[*] Модель: {args.model}")
    print(f"[*] Відео: {[v.name for v in args.videos]}")

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    predictor = EmotionPredictor(model_path=args.model)
    sanity = {"done": False, "max_diff": None}

    records: list[dict] = []
    for v in args.videos:
        records.extend(process_video(v, session, predictor, sanity))

    if not records:
        raise SystemExit("[STOP] Жодного обличчя не знайдено в усіх відео.")

    labels = assign_performer_labels(records)
    summary = summarize(records, labels)
    summary.update({
        "model": str(args.model),
        "videos": [v.name for v in args.videos],
        "sanity_max_diff_single_vs_predictor": sanity["max_diff"],
    })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / f"video_tta_{args.tag}.json"
    csv_path = OUTPUT_DIR / f"video_tta_{args.tag}_frames.csv"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    pd.DataFrame(records).to_csv(csv_path, index=False)

    st = summary["sign_test"]
    pa = summary["performer_accuracy"]
    print("\n" + "=" * 60)
    print(f"Записів (кадрів з обличчями): {summary['n_records']} | "
          f"треків з ≥2 кадрами: {summary['n_tracks_with_2plus_frames']}")
    print(f"Середнє мерехтіння  single: {summary['mean_flicker_single']} | tta: {summary['mean_flicker_tta']}")
    print(f"Sign test по треках: TTA менше мерехтить у {st['tracks_tta_less_flicker']}, "
          f"більше у {st['tracks_tta_more_flicker']}, однакові {st['tracks_equal']}, "
          f"p={st['p_value_two_sided']:.4f}")
    if pa:
        print(f"Точність на кадрах виконавця ({pa['frames']}): "
              f"single={pa['accuracy_single']:.4f} | tta={pa['accuracy_tta']:.4f}")
    print(f"Розподіл передбачень single: {summary['prediction_distribution_single']}")
    print(f"Розподіл передбачень tta:    {summary['prediction_distribution_tta']}")
    print("=" * 60)
    print(f"[*] Звіт: {json_path}")
    print(f"[*] Кадри: {csv_path}")


if __name__ == "__main__":
    main()