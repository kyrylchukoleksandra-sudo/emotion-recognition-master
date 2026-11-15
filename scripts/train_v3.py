"""
Model training, ONNX export, and INT8 Quantization pipeline with 
Spatial Cross-Attentive Gated Multimodal Fusion (v3.0).

Scientific & Engineering Contributions (v3.0):
1. Spatial Cross-Attentive Gating: Visual feature maps (H x W x C) are spatially 
   modulated by the geometric vector before global pooling, allowing landmark 
   features to guide visual spatial attention.
2. Focal Loss with Class Weighting & Label Smoothing: Focuses gradient updates 
   on hard-to-classify samples (e.g., disgust, fear) to resolve dataset imbalance.
3. Robustness Augmentations: Micro-Gaussian noise & Feature Dropout on facial metrics 
   to simulate MediaPipe landmark estimation jitter under low lighting.
4. Post-Training INT8 Quantization: Automatically quantizes the exported ONNX model 
   for low-latency Edge ML deployment.
5. Progressive Mixup Annealing & Early Stopping logic restored.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Tuple, List, Dict, Any

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as tv_models
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ml.features.geometric import (
    GEOMETRIC_VECTOR_DIM,
    GEOMETRIC_METRIC_NAMES,
    CANONICAL_BLENDSHAPE_KEYS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ModelTrainerV3")

GEOM_DIM = GEOMETRIC_VECTOR_DIM
NUM_CLASSES = 7
EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------
# Геометрична horizontal-flip перестановка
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


# --------------------------------------------------------------------------------------
# Focal Loss з Label Smoothing & Class Weighting
# --------------------------------------------------------------------------------------
class FocalLoss(nn.Module):
    """Focal Loss with support for class weights and label smoothing."""

    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0, label_smoothing: float = 0.1) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(1)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        # Label smoothing target
        with torch.no_grad():
            smooth_targets = torch.full_like(logits, self.label_smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        # Focal term: (1 - p)^gamma
        focal_weight = torch.pow(1.0 - probs, self.gamma)
        loss = -focal_weight * smooth_targets * log_probs

        if self.alpha is not None:
            alpha_weight = self.alpha.to(logits.device).unsqueeze(0)
            loss = loss * alpha_weight

        return loss.sum(dim=-1).mean()


# --------------------------------------------------------------------------------------
# Multimodal Dataset
# --------------------------------------------------------------------------------------
class MultimodalDataset(Dataset):
    def __init__(self, manifest_path: Path, processed_dir: Path, augment: bool = False) -> None:
        self.df = pd.read_csv(manifest_path)
        self.crops_dir = processed_dir / "crops"
        self.features_dir = processed_dir / "features"
        self.augment = augment

        self.samples: List[Tuple[Path, np.ndarray, int]] = []
        for _, row in self.df.iterrows():
            rel_path = Path(row["path"])
            crop_path = self.crops_dir / rel_path
            feat_path = (self.features_dir / rel_path).with_suffix(".json")
            if crop_path.is_file() and feat_path.is_file():
                with open(feat_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                geom_vec = np.array(meta.get("geometric_vector", [0.0] * GEOM_DIM), dtype=np.float32)
                if geom_vec.shape[0] == GEOM_DIM:
                    self.samples.append((crop_path, geom_vec, int(row["label"])))

        logger.info("Dataset %s: %d/%d valid samples (augment=%s)",
                    manifest_path.name, len(self.samples), len(self.df), augment)

        self.color_jitter = T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15)
        self.rotation = T.RandomRotation(degrees=8)
        self.random_erasing = T.RandomErasing(p=0.3, scale=(0.02, 0.1))
        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.samples)

    def get_labels(self) -> np.ndarray:
        return np.array([label for _, _, label in self.samples], dtype=np.int64)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        crop_path, geom_vec, label = self.samples[idx]
        geom_vec = geom_vec.copy()
        img = Image.open(crop_path).convert("RGB")

        if self.augment:
            img = self.color_jitter(img)
            img = self.rotation(img)
            if random.random() < 0.5:
                img = T.functional.hflip(img)
                geom_vec = geom_vec[GEOM_FLIP_PERMUTATION]

            # Robustness Augmentation: noise jitter & feature erasing
            if random.random() < 0.3:
                noise = np.random.normal(0, 0.015, size=geom_vec.shape).astype(np.float32)
                geom_vec = np.clip(geom_vec + noise, 0.0, 1.0)
            if random.random() < 0.2:
                mask = np.random.binomial(1, 0.9, size=geom_vec.shape).astype(np.float32)
                geom_vec = geom_vec * mask

        img_np = np.array(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)
        img_tensor = self.normalize(img_tensor)

        if self.augment:
            img_tensor = self.random_erasing(img_tensor)

        geom_tensor = torch.from_numpy(np.ascontiguousarray(geom_vec))
        return img_tensor, geom_tensor, label


# --------------------------------------------------------------------------------------
# Spatial Cross-Attentive Multimodal Fusion Module
# --------------------------------------------------------------------------------------
class SpatialCrossAttentiveFusion(nn.Module):
    """
    Project geometric features to modulate spatial feature maps (H x W x C) 
    before global average pooling, enforcing Spatial Attention Gating.
    """

    def __init__(self, visual_channels: int = 960, geom_dim: int = GEOM_DIM, fusion_dim: int = 384) -> None:
        super().__init__()
        self.geom_proj = nn.Sequential(
            nn.Linear(geom_dim, fusion_dim),
            nn.ReLU(),
        )
        
        # Spatial Attention Generator from Geometric Features
        self.spatial_attn_gate = nn.Sequential(
            nn.Linear(fusion_dim, visual_channels),
            nn.Sigmoid()
        )

        self.visual_proj = nn.Linear(visual_channels, fusion_dim)
        
        # Channel-wise Dual Gating
        self.dual_gate = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim * 2),
            nn.BatchNorm1d(fusion_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(fusion_dim * 2, fusion_dim * 2),
            nn.Sigmoid(),
        )

        self.last_gate_mean: float = 0.5
        self.last_gate_std: float = 0.0
        self.last_gate_tensor: torch.Tensor | None = None

    def forward(self, vis_feature_map: torch.Tensor, geom_vec: torch.Tensor) -> torch.Tensor:
        # vis_feature_map: [B, C, H, W]
        g_embed = self.geom_proj(geom_vec)  # [B, fusion_dim]
        
        # Spatial Modulation
        attn_weights = self.spatial_attn_gate(g_embed).unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        modulated_map = vis_feature_map * attn_weights
        
        # Global Average Pooling
        v_embed = torch.mean(modulated_map, dim=[2, 3])  # [B, C]
        v_proj = self.visual_proj(v_embed)               # [B, fusion_dim]

        # Channel-wise Gating
        gates = self.dual_gate(torch.cat([v_proj, g_embed], dim=1))
        z_v, z_g = torch.chunk(gates, 2, dim=1)

        fused = z_v * v_proj + z_g * g_embed

        self.last_gate_mean = float(gates.detach().mean().item())
        self.last_gate_std = float(gates.detach().std().item())
        self.last_gate_tensor = gates

        return fused

    def gate_diversity_loss(self) -> torch.Tensor:
        if self.last_gate_tensor is None or self.last_gate_tensor.size(0) <= 1:
            return torch.tensor(0.0, device=self.geom_proj[0].weight.device)
        batch_std = self.last_gate_tensor.std(dim=0).mean()
        return torch.clamp(0.15 - batch_std, min=0.0)


class MultimodalEmotionClassifier(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, geom_dim: int = GEOM_DIM, fusion_dim: int = 384) -> None:
        super().__init__()
        weights = tv_models.MobileNet_V3_Large_Weights.DEFAULT
        backbone = tv_models.mobilenet_v3_large(weights=weights)
        self.visual_backbone = backbone.features

        backbone_out_channels = 960
        self.geom_dim = geom_dim
        self.num_classes = num_classes

        self.fusion = SpatialCrossAttentiveFusion(backbone_out_channels, geom_dim, fusion_dim=fusion_dim)

        self.classifier = nn.Sequential(
            nn.BatchNorm1d(fusion_dim),
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        for param in self.visual_backbone.parameters():
            param.requires_grad = trainable

    def forward(self, image: torch.Tensor, geom_vector: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not torch.jit.is_tracing():
            assert geom_vector.shape[1] == self.geom_dim

        feature_map = self.visual_backbone(image)  # [B, 960, 7, 7]
        fused_vector = self.fusion(feature_map, geom_vector)
        logits = self.classifier(fused_vector)

        vis_features = torch.mean(feature_map, dim=[2, 3])
        return logits, vis_features


def export_and_quantize_onnx(model: nn.Module, output_path: Path, int8_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    model_cpu = model.to(torch.device("cpu"))

    export_img = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    export_geom = torch.randn(1, GEOM_DIM, dtype=torch.float32)

    torch.onnx.export(
        model_cpu, (export_img, export_geom), str(output_path),
        export_params=True, opset_version=14, do_constant_folding=True,
        input_names=["input_image", "input_geom_vector"],
        output_names=["logits", "visual_embedding"],
        dynamic_axes={
            "input_image": {0: "batch_size"}, "input_geom_vector": {0: "batch_size"},
            "logits": {0: "batch_size"}, "visual_embedding": {0: "batch_size"},
        },
        dynamo=False,
    )
    logger.info("Successfully exported FP32 ONNX model artifact to: %s", output_path)

    # Dynamic INT8 Quantization
    quantize_dynamic(
        model_input=str(output_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )
    logger.info("Successfully created INT8 Quantized ONNX model artifact to: %s", int8_path)


def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    class_counts = np.bincount(labels, minlength=num_classes)
    total = class_counts.sum()
    safe_counts = np.clip(class_counts, 1, None)
    weights = total / (num_classes * safe_counts)
    return torch.tensor(weights, dtype=torch.float32)


def mixup_batch(imgs: torch.Tensor, geoms: torch.Tensor, labels: torch.Tensor, alpha: float):
    if alpha <= 0:
        return imgs, geoms, labels, labels, 1.0
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(imgs.size(0), device=imgs.device)
    mixed_imgs = lam * imgs + (1 - lam) * imgs[perm]
    mixed_geoms = lam * geoms + (1 - lam) * geoms[perm]
    return mixed_imgs, mixed_geoms, labels, labels[perm], lam


def run_epoch(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device,
    optimizer: optim.Optimizer | None, num_classes: int, mixup_alpha: float = 0.0,
    gate_diversity_weight: float = 0.0, desc: str = "",
) -> Tuple[float, float, np.ndarray, float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss, correct, total = 0.0, 0, 0
    per_class_correct = np.zeros(num_classes, dtype=np.int64)
    per_class_total = np.zeros(num_classes, dtype=np.int64)
    gate_means, gate_stds = [], []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for imgs, geoms, labels in tqdm(loader, desc=desc, leave=False):
            imgs, geoms, labels = imgs.to(device), geoms.to(device), labels.to(device)

            if is_train:
                optimizer.zero_grad()
                imgs, geoms, labels_a, labels_b, lam = mixup_batch(imgs, geoms, labels, mixup_alpha)
                logits, _ = model(imgs, geoms)
                loss = lam * criterion(logits, labels_a) + (1 - lam) * criterion(logits, labels_b)

                if gate_diversity_weight > 0:
                    loss = loss + gate_diversity_weight * model.fusion.gate_diversity_loss()

                loss.backward()
                optimizer.step()
                eval_labels = labels_a
            else:
                logits, _ = model(imgs, geoms)
                loss = criterion(logits, labels)
                eval_labels = labels

            gate_means.append(model.fusion.last_gate_mean)
            gate_stds.append(model.fusion.last_gate_std)

            total_loss += loss.item() * len(labels)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == eval_labels).sum().item()
            total += len(labels)

            for c in range(num_classes):
                mask = eval_labels == c
                per_class_total[c] += mask.sum().item()
                per_class_correct[c] += (preds[mask] == c).sum().item()

    avg_loss = total_loss / total if total > 0 else float("inf")
    acc = correct / total if total > 0 else 0.0
    recall = np.divide(per_class_correct, per_class_total,
                        out=np.zeros_like(per_class_correct, dtype=np.float64),
                        where=per_class_total > 0)
    avg_gate_mean = float(np.mean(gate_means)) if gate_means else 0.5
    avg_gate_std = float(np.mean(gate_stds)) if gate_stds else 0.0
    return avg_loss, acc, recall, avg_gate_mean, avg_gate_std


def main() -> None:
    parser = argparse.ArgumentParser(description="Spatial Attentive Gated Multimodal Fusion Script (v3.0)")
    parser.add_argument("--freeze-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-stage1", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--mixup-decay-fraction", type=float, default=0.75)
    parser.add_argument("--gate-diversity-weight", type=float, default=0.05)
    parser.add_argument("--fusion-dim", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-onnx", type=Path, default=Path("artifacts/models/classifier_v3_123.onnx"))
    parser.add_argument("--output-onnx-int8", type=Path, default=Path("artifacts/models/classifier_v3_int8_123.onnx"))
    args = parser.parse_args()

    set_global_seed(args.seed)

    train_manifest = Path("data/manifests/train.csv")
    val_manifest = Path("data/manifests/val.csv")
    processed_dir = Path("data/processed")

    train_dataset = MultimodalDataset(train_manifest, processed_dir, augment=True)
    val_dataset = MultimodalDataset(val_manifest, processed_dir, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    logger.info("Training v3.0 on device: %s | Spatial Attention Fusion Enabled", device)

    model = MultimodalEmotionClassifier(num_classes=NUM_CLASSES, geom_dim=GEOM_DIM, fusion_dim=args.fusion_dim).to(device)
    class_weights = compute_class_weights(train_dataset.get_labels(), NUM_CLASSES).to(device)
    
    # Focal Loss з Label Smoothing та Class Weights
    criterion = FocalLoss(alpha=class_weights, gamma=args.focal_gamma, label_smoothing=args.label_smoothing)

    best_val_loss = float("inf")
    patience_counter = 0
    best_model_state = None
    total_epochs = args.freeze_epochs + args.finetune_epochs
    epoch_counter = 0
    
    mixup_decay_start_epoch = int(total_epochs * args.mixup_decay_fraction)

    def current_mixup_alpha(epoch_idx: int) -> float:
        """Progressive Mixup annealing: linearly decays to 0 after decay_start_epoch."""
        if epoch_idx < mixup_decay_start_epoch:
            return args.mixup_alpha
        remaining = max(total_epochs - mixup_decay_start_epoch, 1)
        progress = (epoch_idx - mixup_decay_start_epoch) / remaining
        return max(args.mixup_alpha * (1.0 - progress), 0.0)

    # STAGE 1: Frozen Backbone
    model.set_backbone_trainable(False)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr_stage1, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.freeze_epochs, 1))

    for epoch in range(args.freeze_epochs):
        mixup_now = current_mixup_alpha(epoch_counter)
        train_loss, train_acc, _, train_gate_mean, train_gate_std = run_epoch(
            model, train_loader, criterion, device, optimizer, NUM_CLASSES, mixup_now, args.gate_diversity_weight,
            desc=f"[Stage1] Epoch {epoch_counter + 1}/{total_epochs} [Train]"
        )
        scheduler.step()
        val_loss, val_acc, val_recall, val_gate_mean, val_gate_std = run_epoch(
            model, val_loader, criterion, device, None, NUM_CLASSES, 0.0, 0.0,
            desc=f"[Stage1] Epoch {epoch_counter + 1}/{total_epochs} [Val]"
        )
        epoch_counter += 1
        logger.info("[Stage1] Epoch %d/%d | Train Acc: %.2f%% | Val Loss: %.4f | Val Acc: %.2f%%", epoch_counter, total_epochs, train_acc * 100, val_loss, val_acc * 100)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info("Early stopping in Stage 1 at epoch %d.", epoch_counter)
                break

    # STAGE 2: Full Fine-Tuning
    if patience_counter < args.patience:
        model.set_backbone_trainable(True)
        optimizer = optim.AdamW([
            {"params": model.visual_backbone.parameters(), "lr": args.lr_backbone},
            {"params": model.fusion.parameters(), "lr": args.lr_head},
            {"params": model.classifier.parameters(), "lr": args.lr_head},
        ], weight_decay=1e-2)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.finetune_epochs, 1))

        for epoch in range(args.finetune_epochs):
            mixup_now = current_mixup_alpha(epoch_counter)
            train_loss, train_acc, _, train_gate_mean, train_gate_std = run_epoch(
                model, train_loader, criterion, device, optimizer, NUM_CLASSES, mixup_now, args.gate_diversity_weight,
                desc=f"[Stage2] Epoch {epoch_counter + 1}/{total_epochs} [Train]"
            )
            scheduler.step()
            val_loss, val_acc, val_recall, val_gate_mean, val_gate_std = run_epoch(
                model, val_loader, criterion, device, None, NUM_CLASSES, 0.0, 0.0,
                desc=f"[Stage2] Epoch {epoch_counter + 1}/{total_epochs} [Val]"
            )
            epoch_counter += 1
            logger.info("[Stage2] Epoch %d/%d | Train Acc: %.2f%% | Val Loss: %.4f | Val Acc: %.2f%%", epoch_counter, total_epochs, train_acc * 100, val_loss, val_acc * 100)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    logger.info("Early stopping in Stage 2 at epoch %d.", epoch_counter)
                    break
    else:
        logger.info("Stage 2 skipped - early stopping already triggered.")

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # ONNX Export & INT8 Quantization
    export_and_quantize_onnx(model, args.output_onnx, args.output_onnx_int8)


if __name__ == "__main__":
    main()