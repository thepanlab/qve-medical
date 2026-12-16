#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ChestMNIST (14 binary labels, multi-label) with the SigLIP2 or DINOv2 comparison backbone;
AutoAugment as for QVE. Accuracy is the mean over labels of per-label accuracy at 0.5;
model selection uses the mean validation AUC.

Usage:
    python train_chestmnist.py --backbone dinov2 --data_root /path/to/medmnist \
        --epochs 15 --batch_size 32 --lr 2e-5 --backbone_lr 2e-5 --use_augmentation --seed 42
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm.auto import tqdm

from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))                   # comparison_backbones
_sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))  # helpers shared with QVE
from comparison_backbones import (add_backbone_args, finalize_backbone_args, setup_backbone,
                                  make_collate, forward_comparison, input_description, backbone_config)
from multi_tap_extractor import MultiTapExtractor
from depth_fusion import FusionAndPooling, TokenWiseDepthFusion
from cross_attn_mil import CrossAttnMILHead, MILPrototypeHead

# Optional: AutoAugment for data augmentation
try:
    from torchvision import transforms
    AUTOAUGMENT_AVAILABLE = True
except ImportError:
    AUTOAUGMENT_AVAILABLE = False
    print("Warning: torchvision not available, AutoAugment disabled")


# -----------------------
# ChestMNIST Info
# -----------------------
CHESTMNIST_INFO = {
    "num_labels": 14,
    "label_names": [
        "atelectasis", "cardiomegaly", "effusion", "infiltration",
        "mass", "nodule", "pneumonia", "pneumothorax",
        "consolidation", "edema", "emphysema", "fibrosis",
        "pleural_thickening", "hernia"
    ]
}


# -----------------------
# Utility functions
# -----------------------
def seed_everything(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _dig(model, path: str):
    cur = model
    for attr in path.split("."):
        if not hasattr(cur, attr):
            return None
        cur = getattr(cur, attr)
    return cur


def _pick_vision_backbone(cand) -> Optional[torch.nn.Module]:
    if cand is None:
        return None
    for subname in ["vision_model", "visual", "image_encoder", "backbone", "model"]:
        if hasattr(cand, subname):
            sub = getattr(cand, subname)
            if isinstance(sub, torch.nn.Module):
                return sub
    return cand if isinstance(cand, torch.nn.Module) else None


def find_vision_backbone(model) -> torch.nn.Module:
    entry_paths = [
        "vision_tower", "model.vision_tower", "model.model.vision_tower",
        "visual", "model.visual", "vision_model", "model.vision_model",
        "image_encoder", "model.image_encoder", "vision_backbone", "model.vision_backbone",
        "vision_tower.vision_tower", "model.vision_tower.vision_tower",
    ]
    for p in entry_paths:
        cand = _dig(model, p)
        vb = _pick_vision_backbone(cand)
        if isinstance(vb, torch.nn.Module):
            return vb
    if hasattr(model, "get_vision_tower"):
        try:
            cand = model.get_vision_tower()
            vb = _pick_vision_backbone(cand)
            if isinstance(vb, torch.nn.Module):
                return vb
        except Exception:
            pass
    for name, module in model.named_modules():
        low = (name + " " + module.__class__.__name__).lower()
        if any(k in low for k in ("vision", "visual", "image", "clip", "siglip")) and "projector" not in low:
            if hasattr(module, "forward") and len(list(module.children())) > 0:
                return module
    raise AttributeError("Could not locate a vision backbone in this Qwen*-VL build.")


def count_parameters(model, trainable_only=True):
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def print_trainable_parameters(model):
    trainable = count_parameters(model, trainable_only=True)
    total = count_parameters(model, trainable_only=False)
    print(f"Trainable params: {trainable:,} || Total params: {total:,} || Trainable%: {100 * trainable / total:.2f}%")


# -----------------------
# Model configuration
# -----------------------
def configure_model_training(
    base_model,
    vision_backbone,
    mode: str = "frozen",
    unfreeze_layers: int = 0,
    gradient_checkpointing: bool = False
):
    print(f"\n{'='*60}")
    print(f"Configuring model in '{mode}' mode")
    print(f"{'='*60}")

    for p in base_model.parameters():
        p.requires_grad = False

    if mode == "frozen":
        print("✓ All parameters frozen (feature extraction only)")
        base_model.eval()
        vision_backbone.eval()

    elif mode == "full_finetune":
        print("✓ Unfreezing entire vision backbone for full fine-tuning")
        for p in vision_backbone.parameters():
            p.requires_grad = True
        vision_backbone.train()

        if gradient_checkpointing:
            print("✓ Enabling gradient checkpointing")
            if hasattr(base_model, 'gradient_checkpointing_enable'):
                base_model.gradient_checkpointing_enable()
            elif hasattr(vision_backbone, 'gradient_checkpointing_enable'):
                vision_backbone.gradient_checkpointing_enable()

    elif mode == "partial_finetune":
        if unfreeze_layers <= 0:
            raise ValueError("For partial_finetune, unfreeze_layers must be > 0")

        print(f"✓ Unfreezing last {unfreeze_layers} layer(s) of vision backbone")

        all_params = list(vision_backbone.named_parameters())
        layer_names = []
        for name, _ in all_params:
            for pattern in ["blocks.", "layers.", "layer.", "encoder.layer."]:
                if pattern in name:
                    try:
                        layer_num = int(name.split(pattern)[1].split(".")[0])
                        layer_names.append((name, layer_num))
                    except (IndexError, ValueError):
                        continue
                    break

        if layer_names:
            unique_layers = sorted(set(ln[1] for ln in layer_names))
            layers_to_unfreeze = unique_layers[-unfreeze_layers:]
            print(f"  Found layers: {unique_layers}")
            print(f"  Unfreezing layers: {layers_to_unfreeze}")

            unfrozen_count = 0
            for name, param in vision_backbone.named_parameters():
                for ln, layer_num in layer_names:
                    if name == ln and layer_num in layers_to_unfreeze:
                        param.requires_grad = True
                        unfrozen_count += 1
                        break
            print(f"  Unfrozen {unfrozen_count} parameters")
        else:
            print("  Could not identify layer structure, unfreezing last parameters by position")
            total_params = len(all_params)
            start_idx = max(0, total_params - int(total_params * unfreeze_layers / 10))
            for idx, (name, param) in enumerate(all_params):
                if idx >= start_idx:
                    param.requires_grad = True

        vision_backbone.train()

        if gradient_checkpointing:
            print("✓ Enabling gradient checkpointing")
            if hasattr(base_model, 'gradient_checkpointing_enable'):
                base_model.gradient_checkpointing_enable()
            elif hasattr(vision_backbone, 'gradient_checkpointing_enable'):
                vision_backbone.gradient_checkpointing_enable()

    else:
        raise ValueError(f"Unknown mode: {mode}")

    print(f"\nVision Backbone Parameters:")
    print_trainable_parameters(vision_backbone)

    return base_model, vision_backbone


# -----------------------
# Collate & vision forward
# -----------------------
# def _infer_grid_thw_from_pixels(pixel_values: torch.Tensor) -> torch.Tensor:
#     B, C, H, W = pixel_values.shape
#     for patch in (14, 16):
#         if H % patch == 0 and W % patch == 0:
#             gh, gw = H // patch, W // patch
#             return torch.tensor([[1, gh, gw]] * B, dtype=torch.int32, device=pixel_values.device)
#     gh, gw = max(1, round(H / 14)), max(1, round(W / 14))
#     return torch.tensor([[1, gh, gw]] * B, dtype=torch.int32, device=pixel_values.device)


def make_collate_dynamic(processor, min_pixels: int, max_pixels: int):
    """Dynamic resolution collate using min_pixels and max_pixels."""
    def collate(batch):
        imgs, ys, paths = zip(*batch)
        
        try:
            enc = processor(
                images=list(imgs),
                text=[""] * len(imgs),
                return_tensors="pt",
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
        except TypeError as e:
            print(f"[ERROR] Processor doesn't support min_pixels/max_pixels: {e}")
            raise RuntimeError(
                "Qwen3-VL processor requires min_pixels and max_pixels parameters."
            )
        
        pixel = enc["pixel_values"]
        grid = enc.get("image_grid_thw", enc.get("grid_thw", None))
        
        if grid is None:
            # grid = _infer_grid_thw_from_pixels(pixel)
            pass
        if not torch.is_tensor(grid):
            grid = torch.tensor(grid)
        
        # Multi-label: keep as float array
        y = torch.tensor(np.array(ys), dtype=torch.float32)
        
        return pixel, grid, y, paths
    
    return collate


def _qwen_forward_vision_positional(vision_backbone, pixel_values: torch.Tensor,
                              grid_thw: torch.Tensor,
                              requires_grad: bool = False) -> torch.Tensor:
    """Forward pass with proper per-image feature aggregation."""
    if requires_grad:
        out = vision_backbone(pixel_values, grid_thw)
    else:
        with torch.no_grad():
            out = vision_backbone(pixel_values, grid_thw)

    feats = None
    if isinstance(out, (tuple, list)):
        feats = out[0]
    else:
        feats = getattr(out, "last_hidden_state", None) or getattr(out, "pooler_output", None)
        if feats is None:
            for v in out.__dict__.values():
                if torch.is_tensor(v):
                    feats = v
                    break
    
    if feats is None:
        raise RuntimeError("Cannot find tensor features in vision output.")
    
    feats = feats.float()
    
    if feats.ndim == 3:
        batch_size = feats.shape[0]
        if batch_size == grid_thw.shape[0]:
            feats = feats.mean(dim=1)
        else:
            print(f"[WARN] Batch size mismatch: feats={batch_size}, grid={grid_thw.shape[0]}")
            feats = feats.mean(dim=1)
    
    elif feats.ndim == 2:
        first_dim = feats.shape[0]
        batch_size = grid_thw.shape[0]
        
        if first_dim == batch_size:
            pass
        elif first_dim % batch_size == 0:
            patches_per_image = first_dim // batch_size
            feats_reshaped = feats.reshape(batch_size, patches_per_image, -1)
            feats = feats_reshaped.mean(dim=1)
        else:
            print(f"[WARN] Uneven patches: {first_dim} patches for {batch_size} images")
            patches_per_image = (grid_thw[:, 1] * grid_thw[:, 2]).tolist()
            total_patches_from_grid = sum(patches_per_image)
            
            if first_dim == total_patches_from_grid:
                aggregated_feats = []
                start_idx = 0
                for num_patches in patches_per_image:
                    num_patches = int(num_patches)
                    end_idx = start_idx + num_patches
                    img_feats = feats[start_idx:end_idx]
                    img_feats_avg = img_feats.mean(dim=0, keepdim=True)
                    aggregated_feats.append(img_feats_avg)
                    start_idx = end_idx
                feats = torch.cat(aggregated_feats, dim=0)
            else:
                aggregated_feats = []
                start_idx = 0
                for grid_patches in patches_per_image:
                    proportion = grid_patches / total_patches_from_grid
                    actual_tokens = int(first_dim * proportion)
                    if start_idx + actual_tokens > first_dim:
                        actual_tokens = first_dim - start_idx
                    end_idx = start_idx + actual_tokens
                    img_feats = feats[start_idx:end_idx]
                    if img_feats.size(0) > 0:
                        img_feats_avg = img_feats.mean(dim=0, keepdim=True)
                    else:
                        img_feats_avg = torch.zeros(1, feats.size(1), device=feats.device, dtype=feats.dtype)
                    aggregated_feats.append(img_feats_avg)
                    start_idx = end_idx
                feats = torch.cat(aggregated_feats, dim=0)
    else:
        raise ValueError(f"Unexpected feature tensor shape: {feats.shape}")
    
    return feats


def get_logits_from_head(head, feats, mask=None):
    """Unified forward for both linear and MIL heads."""
    if isinstance(head, (CrossAttnMILHead, MILPrototypeHead)):
        # MIL head returns (logits, attention)
        logits, _ = head(feats, mask)
    else:
        # Linear head returns logits directly
        logits = head(feats)
    return logits


# -----------------------
# Multi-label head
# -----------------------
class MultiLabelHead(nn.Module):
    """Simple linear head for multi-label classification."""
    def __init__(self, in_dim: int, num_labels: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_labels)
    
    def forward(self, x):
        return self.fc(x)  # Returns logits for BCEWithLogitsLoss


forward_vision_positional = forward_comparison  # SigLIP2 or DINOv2, chosen by --backbone


# -----------------------
# Train / Eval
# -----------------------
def train_one_epoch(vb, dl_train, head, optimizer, pos_weights,
                    device="cuda", amp=True,
                    epoch=1, total_epochs=1, requires_grad=False,
                    extractor=None, fusion_module=None):
    head.train()

    if fusion_module is not None:
        fusion_module.train()

    if requires_grad:
        vb.train()
    else:
        vb.eval()

    tot_loss = 0.0
    tot_seen = 0

    use_scaler = amp and device.startswith("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    if use_scaler and dtype == torch.bfloat16:
        use_scaler = False
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

    pbar = tqdm(dl_train, desc=f"[Epoch {epoch:02d}/{total_epochs:02d}] train", leave=False)

    for pixel_values, grid_thw, y, _paths in pbar:
        pixel_values = pixel_values.to(device, non_blocking=True)
        grid_thw = grid_thw.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast('cuda', enabled=amp and device.startswith("cuda"), dtype=dtype):
            if extractor is not None:
                tapped_features, mask = extractor(pixel_values, grid_thw, requires_grad=requires_grad)
                feats = fusion_module(tapped_features, mask)
            else:
                feats = forward_vision_positional(vb, pixel_values, grid_thw, requires_grad=requires_grad)
                mask = None
            
            logits = get_logits_from_head(head, feats, mask)
            
            # Multi-label binary cross-entropy loss
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weights)

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        batch_size = y.size(0)
        tot_loss += loss.item() * batch_size
        tot_seen += batch_size

        pbar.set_postfix({"loss": f"{tot_loss / max(1, tot_seen):.4f}"})

    return {"train_loss": tot_loss / max(1, tot_seen)}


@torch.no_grad()
def evaluate(vb, dl, head, num_labels, device="cuda", desc="val",
             extractor=None, fusion_module=None):
    """Evaluation for multi-label classification."""
    head.eval()
    if fusion_module is not None:
        fusion_module.eval()
    vb.eval()
    
    all_y = []
    all_probs = []
    all_preds = []
    tot_loss = 0.0
    tot_seen = 0

    pbar = tqdm(dl, desc=f"[{desc}]", leave=False)

    for pixel_values, grid_thw, y, _paths in pbar:
        pixel_values = pixel_values.to(device, non_blocking=True)
        grid_thw = grid_thw.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        
        if extractor is not None:
            tapped_features, mask = extractor(pixel_values, grid_thw, requires_grad=False)
            feats = fusion_module(tapped_features, mask)
        else:
            feats = forward_vision_positional(vb, pixel_values, grid_thw, requires_grad=False)
            mask = None
        
        feats = feats.to(next(head.parameters()).dtype)
        logits = get_logits_from_head(head, feats, mask)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

        tot_loss += loss.item() * y.size(0)
        tot_seen += y.size(0)
        
        all_y.append(y.detach().cpu())
        all_probs.append(probs.detach().cpu())
        all_preds.append(preds.detach().cpu())

        pbar.set_postfix({"loss": f"{tot_loss/max(1,tot_seen):.4f}"})

    y_true = torch.cat(all_y, dim=0).numpy()   # [N, num_labels]
    y_probs = torch.cat(all_probs, dim=0).numpy()  # [N, num_labels]
    y_pred = torch.cat(all_preds, dim=0).numpy()   # [N, num_labels]
    
    # Calculate per-label AUC
    try:
        from sklearn.metrics import roc_auc_score
        per_label_auc = []
        for i in range(num_labels):
            # Check if label has both classes
            if len(np.unique(y_true[:, i])) > 1:
                auc = roc_auc_score(y_true[:, i], y_probs[:, i])
                per_label_auc.append(auc)
            else:
                per_label_auc.append(float('nan'))
        
        # Mean AUC (macro-average across labels)
        valid_aucs = [auc for auc in per_label_auc if not np.isnan(auc)]
        mean_auc = float(np.mean(valid_aucs)) if valid_aucs else float('nan')
        
        # Overall AUC (micro-average - flatten all predictions)
        y_true_flat = y_true.flatten()
        y_probs_flat = y_probs.flatten()
        if len(np.unique(y_true_flat)) > 1:
            overall_auc = roc_auc_score(y_true_flat, y_probs_flat)
        else:
            overall_auc = float('nan')
        
    except ImportError:
        print("Warning: sklearn not available, AUC scores will not be calculated")
        per_label_auc = [float('nan')] * num_labels
        mean_auc = float('nan')
        overall_auc = float('nan')
    
    # Per-label accuracy
    per_label_acc = []
    for i in range(num_labels):
        acc = float(np.mean(y_pred[:, i] == y_true[:, i]))
        per_label_acc.append(acc)
    
    # Average accuracy across labels (macro)
    avg_accuracy = float(np.mean(per_label_acc))
    
    # Overall accuracy (micro - across all predictions)
    overall_accuracy = float(np.mean(y_pred == y_true))
    
    # Subset accuracy (all labels correct for an image)
    subset_acc = float(np.mean(np.all(y_pred == y_true, axis=1)))
    
    metrics = {
        "loss": tot_loss / max(1, tot_seen),
        "mean_auc": mean_auc,        # Macro-average AUC across labels (PRIMARY METRIC)
        "overall_auc": overall_auc,  # Micro-average AUC (all predictions)
        "per_label_auc": per_label_auc,
        "avg_accuracy": avg_accuracy,        # Macro-average accuracy across labels
        "overall_accuracy": overall_accuracy,  # Micro-average accuracy
        "subset_accuracy": subset_acc,         # All labels correct per image
        "per_label_accuracy": per_label_acc,
        "support": tot_seen
    }
    return metrics


# -----------------------
# Dataset
# -----------------------
class ChestMNISTDataset(Dataset):
    """ChestMNIST multi-label dataset from NPZ file."""
    def __init__(self, npz_path: str, split: str = "train", augmentation=None):
        assert split in ["train", "val", "test"]
        self.npz_path = npz_path
        self.split = split
        self.augmentation = augmentation

        data = np.load(npz_path)

        img_key = f"{split}_images"
        lbl_key = f"{split}_labels"
        if img_key not in data or lbl_key not in data:
            raise KeyError(f"NPZ file missing keys '{img_key}' / '{lbl_key}'")

        images = data[img_key]
        labels = data[lbl_key]

        # Multi-label: keep as 2D array [N, num_labels]
        if labels.ndim == 1:
            raise ValueError(f"Multi-label task requires 2D labels, got shape {labels.shape}")
        
        self.images = images
        self.labels = labels.astype(np.float32)
        self.num_labels = labels.shape[1]

        # Calculate label statistics
        label_counts = labels.sum(axis=0)
        aug_str = " (with augmentation)" if augmentation and split == "train" else ""
        print(f"[ChestMNIST] Loaded split='{split}' from {Path(npz_path).name}{aug_str}")
        print(f"  Samples: {len(self.labels)} | Labels: {self.num_labels}")
        print(f"  Positive counts per label: {label_counts.astype(int).tolist()}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        y = self.labels[idx]

        if img.ndim == 2:
            img_hwc = img[:, :, np.newaxis]
        elif img.ndim == 3:
            if img.shape[-1] in (1, 3):
                img_hwc = img
            elif img.shape[0] in (1, 3):
                img_hwc = np.transpose(img, (1, 2, 0))
            else:
                raise ValueError(f"Cannot infer channel dimension from shape {img.shape}")
        else:
            raise ValueError(f"Expected 2D or 3D image, got shape {img.shape}")

        if img_hwc.dtype != np.uint8:
            min_v, max_v = img_hwc.min(), img_hwc.max()
            if max_v <= 1.0:
                img_hwc = (img_hwc * 255.0).clip(0, 255).astype(np.uint8)
            else:
                img_hwc = img_hwc.clip(0, 255).astype(np.uint8)

        if img_hwc.shape[-1] == 1:
            img_hwc = img_hwc[:, :, 0]
            pil_img = Image.fromarray(img_hwc).convert("RGB")
        else:
            pil_img = Image.fromarray(img_hwc)

        # Apply augmentation if specified (only for training)
        if self.augmentation is not None and self.split == "train":
            pil_img = self.augmentation(pil_img)

        pseudo_path = f"{self.split}_{idx}"
        return pil_img, y, pseudo_path


# -----------------------
# Main
# -----------------------
def main():
    parser = argparse.ArgumentParser(description="Train Qwen3-VL on ChestMNIST (Multi-label)")
    
    # Data
    parser.add_argument("--data_root", type=str, required=True,
                        help="Directory containing chestmnist_224.npz")
    parser.add_argument("--out_dir", type=str, default="./chestmnist_runs",
                        help="Output directory")
    
    # Model
    add_backbone_args(parser, max_num_patches=196, img_hw=(224, 224))
    parser.add_argument("--use_multi_tap", action="store_true",
                        help="Use MultiTapExtractor for multi-layer feature extraction")
    parser.add_argument("--tap_layers", nargs="+", type=int, default=[6, 13, 20],
                        help="Which layers to tap (e.g., 6 13 20 for early/mid/late)")
    parser.add_argument("--project_to_dim", type=int, default=4096,
                        help="Project tapped features to this dimension")
    parser.add_argument("--fusion_type", type=str, default="token_attention",
                        choices=["scalar", "token_attention", "gated"],
                        help="Depth fusion strategy")
    parser.add_argument("--pooling_type", type=str, default="mean",
                        choices=["mean", "max", "attention", "cls"],
                        help="Pooling strategy (only used with linear head)")
    
    # MIL configuration
    parser.add_argument("--use_mil", action="store_true",
                        help="Use MIL prototype head instead of linear head")
    parser.add_argument("--num_prototypes", type=int, default=2,
                        help="Number of prototypes per class for MIL")
    parser.add_argument("--prototype_aggregation", type=str, default="max",
                        choices=["max", "mean", "mlp"],
                        help="How to aggregate prototypes in MIL")
    parser.add_argument("--use_cross_attention", action="store_true",
                        help="Use cross-attention reasoning blocks in MIL")
    parser.add_argument("--num_cross_attn_blocks", type=int, default=1,
                        help="Number of cross-attention blocks")
    parser.add_argument("--cross_attn_heads", type=int, default=8,
                        help="Number of attention heads in cross-attention")
    
    # Resolution
    parser.add_argument("--min_pixels", type=int, default=224*224)
    parser.add_argument("--max_pixels", type=int, default=224*224)
    
    # Training
    parser.add_argument("--mode", type=str, default="full_finetune",
                        choices=["frozen", "partial_finetune", "full_finetune"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5,
                        help="Learning rate for head/fusion modules")
    parser.add_argument("--backbone_lr", type=float, default=1e-5,
                        help="Learning rate for vision backbone (if unfrozen)")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    
    # Fine-tuning
    parser.add_argument("--unfreeze_layers", type=int, default=2)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--use_pos_weights", action="store_true",
                        help="Use positive label weights for class imbalance")

    # Data augmentation
    parser.add_argument("--use_augmentation", action="store_true",
                        help="Use AutoAugment for training data augmentation")

    args = parser.parse_args()
    finalize_backbone_args(parser, args)

    # Setup paths
    npz_path = Path(args.data_root) / "chestmnist_224.npz"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    label_names = CHESTMNIST_INFO["label_names"]
    num_labels = CHESTMNIST_INFO["num_labels"]

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"\n{'='*70}")
    print(f"Training Qwen3-VL on ChestMNIST (Multi-Label Classification)")
    print(f"{'='*70}")
    print(f"NPZ: {npz_path}")
    print(f"Output: {out_dir}")
    print(f"Labels: {num_labels}")
    print(f"Mode: {args.mode}")
    print(f"Device: {device}")
    if args.use_multi_tap:
        print(f"Multi-tap: layers {args.tap_layers}, fusion={args.fusion_type}")
    if args.use_mil:
        print(f"MIL: {args.num_prototypes} prototypes, aggregation={args.prototype_aggregation}")
        if args.use_cross_attention:
            print(f"Cross-attention: {args.num_cross_attn_blocks} blocks, {args.cross_attn_heads} heads")

    # Setup augmentation
    augmentation = None
    if args.use_augmentation:
        if not AUTOAUGMENT_AVAILABLE:
            print("\n[WARNING] AutoAugment requested but torchvision not available!")
            print("Install with: pip install torchvision")
            print("Proceeding without augmentation...\n")
        else:
            augmentation = transforms.Compose([
                transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.IMAGENET),
            ])
            print("\n✓ Using AutoAugment (ImageNet policy) for training")

    # Datasets
    ds_train = ChestMNISTDataset(str(npz_path), split="train", augmentation=augmentation)
    ds_val   = ChestMNISTDataset(str(npz_path), split="val")
    ds_test  = ChestMNISTDataset(str(npz_path), split="test")

    # Calculate positive weights for class imbalance
    pos_weights = None
    if args.use_pos_weights:
        label_counts = ds_train.labels.sum(axis=0)
        neg_counts = len(ds_train) - label_counts
        # pos_weight = neg_count / pos_count
        pos_weights = torch.tensor(neg_counts / np.maximum(label_counts, 1), 
                                   dtype=torch.float32, device=device)
        print(f"\n✓ Using positive weights for imbalanced labels")
        print(f"  Pos weights: {pos_weights.cpu().numpy()}")
    else:
        print(f"\n✓ NOT using positive weights (uniform weighting)")

    # Load model
    print("\nLoading Qwen3-VL...")
    processor, vision_backbone = setup_backbone(args)
    base_model = vision_backbone
    print(f"✓ Loaded {args.model_id}")

    # Configure training
    base_model, vision_backbone = configure_model_training(
        base_model, vision_backbone,
        mode=args.mode,
        unfreeze_layers=args.unfreeze_layers,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    # Setup multi-tap extractor if requested
    extractor = None
    fusion_module = None
    if args.use_multi_tap:
        print(f"\n{'='*60}")
        print(f"Initializing Multi-Tap Extractor")
        print(f"{'='*60}")
        extractor = MultiTapExtractor(
            vision_backbone=vision_backbone,
            tap_layers=args.tap_layers,
            project_to_dim=args.project_to_dim,
            use_layernorm=True
        )
        print(f"✓ Multi-tap extractor ready")
        
        # Create fusion module
        print(f"\n{'='*60}")
        print(f"Initializing Depth Fusion Module")
        print(f"{'='*60}")
        print(f"  Fusion type: {args.fusion_type}")
        
        if args.use_mil:
            # MIL does its own pooling, so only use fusion (no pooling)
            fusion_module = TokenWiseDepthFusion(
                hidden_size=args.project_to_dim,
                num_taps=len(args.tap_layers),
                fusion_type=args.fusion_type,
                use_layernorm=True
            ).to(device)
            print(f"  MIL mode: fusion only (no pooling)")
        else:
            # Linear head needs pooled features
            print(f"  Pooling type: {args.pooling_type}")
            fusion_module = FusionAndPooling(
                hidden_size=args.project_to_dim,
                num_taps=len(args.tap_layers),
                fusion_type=args.fusion_type,
                pooling_type=args.pooling_type,
                use_layernorm=True
            ).to(device)
        
        fusion_params = sum(p.numel() for p in fusion_module.parameters())
        print(f"  Fusion parameters: {fusion_params:,}")
        print(f"✓ Fusion module ready")

    collate = make_collate(args, processor, multilabel=True)

    # Infer hidden size
    print("\nInferring feature dimension...")
    dummy_loader = DataLoader(ds_train, batch_size=2, shuffle=False, num_workers=0, collate_fn=collate)
    pixel_dummy, grid_dummy, _, _ = next(iter(dummy_loader))
    pixel_dummy = pixel_dummy.to(device)
    grid_dummy = grid_dummy.to(device)
    
    if args.use_multi_tap:
        with torch.no_grad():
            tapped_features, mask = extractor(pixel_dummy, grid_dummy, requires_grad=False)
            feats = fusion_module(tapped_features, mask)
        hidden_size = feats.shape[-1]
        print(f"✓ Multi-tap + fusion mode: {len(tapped_features)} taps → fused features")
    else:
        with torch.no_grad():
            feats = forward_vision_positional(vision_backbone, pixel_dummy, grid_dummy, requires_grad=False)
        hidden_size = feats.shape[-1]
    
    print(f"✓ Hidden size: {hidden_size}")

    requires_grad = args.mode in ["partial_finetune", "full_finetune"]

    # DataLoaders
    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True,
                         num_workers=args.num_workers, pin_memory=True, collate_fn=collate)
    dl_val   = DataLoader(ds_val,   batch_size=args.batch_size, shuffle=False,
                         num_workers=args.num_workers, pin_memory=True, collate_fn=collate)
    dl_test  = DataLoader(ds_test,  batch_size=args.batch_size, shuffle=False,
                         num_workers=args.num_workers, pin_memory=True, collate_fn=collate)

    # Create head
    if args.use_mil:
        print(f"\n{'='*60}")
        print(f"Initializing MIL Prototype Head")
        print(f"{'='*60}")
        print(f"  Labels: {num_labels}")
        print(f"  Prototypes per label: {args.num_prototypes}")
        print(f"  Aggregation: {args.prototype_aggregation}")
        if args.use_cross_attention:
            print(f"  Cross-attention blocks: {args.num_cross_attn_blocks}")
            print(f"  Cross-attention heads: {args.cross_attn_heads}")
        
        head = CrossAttnMILHead(
            hidden_size=hidden_size,
            num_classes=num_labels,  # Each label gets independent binary decision
            use_cross_attention=args.use_cross_attention,
            num_cross_attn_blocks=args.num_cross_attn_blocks,
            num_cross_attn_heads=args.cross_attn_heads,
            cross_attn_dropout=0.1,
            num_prototypes=args.num_prototypes,
            prototype_aggregation=args.prototype_aggregation,
            mil_dropout=0.1,
        ).to(device)
        
        mil_params = sum(p.numel() for p in head.parameters())
        print(f"  Head parameters: {mil_params:,}")
        print(f"✓ MIL head ready")
    else:
        print(f"\n{'='*60}")
        print(f"Initializing Linear Head")
        print(f"{'='*60}")
        head = MultiLabelHead(in_dim=hidden_size, num_labels=num_labels).to(device)
        print(f"✓ Linear head ready")

    # Optimizer
    if requires_grad:
        param_groups = [
            {'params': head.parameters(), 'lr': args.lr},
            {'params': [p for p in vision_backbone.parameters() if p.requires_grad],
             'lr': args.backbone_lr}
        ]
        if fusion_module is not None:
            param_groups.append({'params': fusion_module.parameters(), 'lr': args.lr})
        optimizer = torch.optim.Adam(param_groups)
    else:
        params = list(head.parameters())
        if fusion_module is not None:
            params += list(fusion_module.parameters())
        optimizer = torch.optim.Adam(params, lr=args.lr)

    # Training loop
    best_val_score = -1.0  # Maximize mean AUC
    best_state = None
    history = []

    print(f"\nStarting training for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        stats = train_one_epoch(
            vision_backbone, dl_train, head, optimizer, pos_weights,
            device=device, amp=True, epoch=epoch, total_epochs=args.epochs,
            requires_grad=requires_grad, extractor=extractor, fusion_module=fusion_module
        )
        print(f"[Epoch {epoch:02d}] train_loss={stats['train_loss']:.4f}")

        val_metrics = evaluate(
            vision_backbone, dl_val, head, num_labels,
            device=device, desc="val", extractor=extractor, fusion_module=fusion_module
        )
        print(f"[Epoch {epoch:02d}] VAL "
              f"mean_auc={val_metrics['mean_auc']:.4f} "
              f"overall_auc={val_metrics['overall_auc']:.4f} "
              f"avg_acc={val_metrics['avg_accuracy']:.4f} "
              f"subset_acc={val_metrics['subset_accuracy']:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": stats['train_loss'],
            "val_loss": val_metrics['loss'],
            "val_mean_auc": val_metrics['mean_auc'],
            "val_overall_auc": val_metrics['overall_auc'],
            "val_avg_acc": val_metrics['avg_accuracy'],
            "val_subset_acc": val_metrics['subset_accuracy'],
        })

        if val_metrics["mean_auc"] > best_val_score:
            best_val_score = val_metrics["mean_auc"]
            best_state = {
                "head": head.state_dict(),
                "val_metrics": val_metrics,
                "epoch": epoch,
            }
            if fusion_module is not None:
                best_state["fusion"] = fusion_module.state_dict()
            
            checkpoint_dict = {
                "head_state_dict": head.state_dict(),
                "epoch": epoch,
                "val_metrics": val_metrics,
            }
            if fusion_module is not None:
                checkpoint_dict["fusion_module_state_dict"] = fusion_module.state_dict()
            if requires_grad:
                checkpoint_dict["vision_backbone_state_dict"] = vision_backbone.state_dict()
            torch.save(checkpoint_dict, str(out_dir / "best_model.pt"))

    # Load best and test
    if best_state is not None:
        head.load_state_dict(best_state["head"])
        if fusion_module is not None and "fusion" in best_state:
            fusion_module.load_state_dict(best_state["fusion"])

    test_metrics = evaluate(
        vision_backbone, dl_test, head, num_labels,
        device=device, desc="test", extractor=extractor, fusion_module=fusion_module
    )

    # --- Secondary metric with the full best-epoch model (backbone + head); the primary metric
    #     keeps the QVE procedure (best-epoch head + final-epoch backbone) ---
    test_metrics_full = None
    if requires_grad and best_state is not None and (out_dir / "best_model.pt").exists():
        _ck = torch.load(out_dir / "best_model.pt", map_location="cpu", weights_only=False)
        _last = {k: v.detach().clone() for k, v in vision_backbone.state_dict().items()}
        vision_backbone.load_state_dict(_ck["vision_backbone_state_dict"])
        test_metrics_full = evaluate(vision_backbone, dl_test, head, num_labels, device=device,
                                     desc="test-full-best-epoch", extractor=extractor, fusion_module=fusion_module)
        vision_backbone.load_state_dict(_last)
        del _ck, _last
        print("[secondary] full best-epoch model evaluated")
    
    print(f"\n{'='*70}")
    print(f"TEST RESULTS - ChestMNIST (Multi-Label)")
    print(f"{'='*70}")
    print(f"Mean AUC (macro):    {test_metrics['mean_auc']:.4f}")
    print(f"Overall AUC (micro): {test_metrics['overall_auc']:.4f}")
    print(f"Avg Accuracy:        {test_metrics['avg_accuracy']:.4f}")
    print(f"Overall Accuracy:    {test_metrics['overall_accuracy']:.4f}")
    print(f"Subset Accuracy:     {test_metrics['subset_accuracy']:.4f}")
    
    print(f"\nPer-label Results:")
    for i, name in enumerate(label_names):
        auc = test_metrics['per_label_auc'][i]
        acc = test_metrics['per_label_accuracy'][i]
        if not np.isnan(auc):
            print(f"  {name:20s}: AUC={auc:.4f}, Acc={acc:.4f}")
        else:
            print(f"  {name:20s}: AUC=N/A, Acc={acc:.4f}")

    # Save checkpoint
    save_dict = {
        "head_state_dict": head.state_dict(),
        "hidden_size": hidden_size,
        "label_names": label_names,
        "num_labels": num_labels,
        "model_id": args.model_id,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "training_mode": args.mode,
        "dataset": "chestmnist",
        "task": "multi-label",
        "best_val": {
            "epoch": best_state["epoch"] if best_state is not None else None,
            "val_metrics": best_state["val_metrics"] if best_state is not None else None,
        },
        "test_metrics": test_metrics,
    }

    if args.use_multi_tap:
        save_dict["use_multi_tap"] = True
        save_dict["tap_layers"] = args.tap_layers
        save_dict["project_to_dim"] = args.project_to_dim
    
    if fusion_module is not None:
        save_dict["fusion_module_state_dict"] = fusion_module.state_dict()
        save_dict["fusion_type"] = args.fusion_type
        save_dict["pooling_type"] = args.pooling_type

    if args.use_mil:
        save_dict["use_mil"] = True
        save_dict["num_prototypes"] = args.num_prototypes
        save_dict["prototype_aggregation"] = args.prototype_aggregation
    
    if args.use_cross_attention:
        save_dict["use_cross_attention"] = True
        save_dict["num_cross_attn_blocks"] = args.num_cross_attn_blocks

    if requires_grad:
        save_dict["vision_backbone_state_dict"] = {
            k: v for k, v in vision_backbone.state_dict().items()
            if any(p.requires_grad for p in vision_backbone.parameters())
        }
    
    torch.save(save_dict, str(out_dir / "checkpoint.pt"))
    
    # Save training history
    history_path = out_dir / "training_history.txt"
    with open(history_path, "w") as f:
        f.write(f"ChestMNIST Multi-Label Classification Training History\n")
        f.write(f"{'='*80}\n\n")
        f.write("Configuration:\n")
        f.write(f"  Dataset: ChestMNIST (14 binary labels)\n")
        f.write(f"  Model: {args.model_id}\n")
        f.write(f"  Training mode: {args.mode}\n")
        f.write(f"  Resolution: {input_description(args)}\n")
        f.write(f"  Batch size: {args.batch_size}\n")
        f.write(f"  Head learning rate: {args.lr}\n")
        if requires_grad:
            f.write(f"  Backbone learning rate: {args.backbone_lr}\n")
        if args.mode == "partial_finetune":
            f.write(f"  Unfrozen layers: {args.unfreeze_layers}\n")
        f.write(f"  Gradient checkpointing: {args.gradient_checkpointing}\n")
        f.write(f"  Use positive weights: {args.use_pos_weights}\n")
        f.write(f"  Use augmentation: {args.use_augmentation}\n")
        f.write(f"  Epochs: {args.epochs}\n\n")
        
        if args.use_multi_tap:
            f.write("Multi-Tap Extractor:\n")
            f.write(f"  Tap layers: {args.tap_layers}\n")
            f.write(f"  Project to dim: {args.project_to_dim}\n")
            f.write(f"  Fusion type: {args.fusion_type}\n")
            if not args.use_mil:
                f.write(f"  Pooling type: {args.pooling_type}\n")
            f.write("\n")
        
        if args.use_mil:
            f.write("MIL Head Configuration:\n")
            f.write(f"  Prototypes per label: {args.num_prototypes}\n")
            f.write(f"  Prototype aggregation: {args.prototype_aggregation}\n")
            if args.use_cross_attention:
                f.write(f"  Cross-attention blocks: {args.num_cross_attn_blocks}\n")
                f.write(f"  Cross-attention heads: {args.cross_attn_heads}\n")
            f.write("\n")
        
        f.write("Training History:\n")
        f.write(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>12} {'Mean AUC':>10} "
                f"{'Overall AUC':>12} {'Avg Acc':>10} {'Subset Acc':>12}\n")
        f.write(f"{'-'*90}\n")
        for h in history:
            f.write(f"{h['epoch']:>6} {h['train_loss']:>12.4f} {h['val_loss']:>12.4f} "
                   f"{h['val_mean_auc']:>10.4f} {h['val_overall_auc']:>12.4f} "
                   f"{h['val_avg_acc']:>10.4f} {h['val_subset_acc']:>12.4f}\n")
        
        f.write(f"\n{'='*90}\n")
        f.write(f"Best Validation Mean AUC: {best_val_score:.4f} (Epoch {best_state['epoch'] if best_state else 'N/A'})\n")
        f.write(f"\nTest Results:\n")
        f.write(f"  Mean AUC (macro):    {test_metrics['mean_auc']:.4f}\n")
        f.write(f"  Overall AUC (micro): {test_metrics['overall_auc']:.4f}\n")
        f.write(f"  Avg Accuracy:        {test_metrics['avg_accuracy']:.4f}\n")
        f.write(f"  Overall Accuracy:    {test_metrics['overall_accuracy']:.4f}\n")
        f.write(f"  Subset Accuracy:     {test_metrics['subset_accuracy']:.4f}\n")
        f.write(f"  Loss:                {test_metrics['loss']:.4f}\n")
        f.write(f"  Support:             {test_metrics['support']}\n")
        
        f.write(f"\nPer-label Results:\n")
        for i, name in enumerate(label_names):
            auc = test_metrics['per_label_auc'][i]
            acc = test_metrics['per_label_accuracy'][i]
            if not np.isnan(auc):
                f.write(f"  {name:20s}: AUC={auc:.4f}, Acc={acc:.4f}\n")
            else:
                f.write(f"  {name:20s}: AUC=N/A, Acc={acc:.4f}\n")
    
    # Save JSON metrics
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({
            "dataset": "chestmnist",
            "task": "multi-label",
            "num_labels": num_labels,
            "label_names": label_names,
            "test_metrics": test_metrics,
            "test_metrics_full_best_epoch": test_metrics_full,
            "best_val": {
                "epoch": best_state["epoch"] if best_state is not None else None,
                "val_metrics": best_state["val_metrics"] if best_state is not None else None,
            },
            "training_config": {
                **backbone_config(args),
                "mode": args.mode,
                "model_id": args.model_id,
                "backbone_lr": args.backbone_lr if requires_grad else None,
                "head_lr": args.lr,
                "unfreeze_layers": args.unfreeze_layers if args.mode == "partial_finetune" else None,
                "gradient_checkpointing": args.gradient_checkpointing,
                "use_pos_weights": args.use_pos_weights,
                "use_augmentation": args.use_augmentation,
                "batch_size": args.batch_size,
                "min_pixels": args.min_pixels,
                "max_pixels": args.max_pixels,
                "use_multi_tap": args.use_multi_tap,
                "tap_layers": args.tap_layers if args.use_multi_tap else None,
                "fusion_type": args.fusion_type if args.use_multi_tap else None,
                "use_mil": args.use_mil,
                "num_prototypes": args.num_prototypes if args.use_mil else None,
            }
        }, f, indent=2)

    print(f"\n✓ Saved checkpoint to {out_dir/'checkpoint.pt'}")
    print(f"✓ Saved best model to {out_dir/'best_model.pt'}")
    print(f"✓ Saved training history to {history_path}")
    print(f"✓ Saved metrics to {out_dir/'metrics.json'}")


if __name__ == "__main__":
    main()