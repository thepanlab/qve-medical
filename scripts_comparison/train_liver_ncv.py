"""OCT Liver nested cross-validation for the SigLIP2 / DINOv2 comparison models: one inner or refit run.

Protocol (Section 2.2): outer leave-one-subject-out over the 5 subjects; inside each outer fold, a grid of
lr {1e-6, 1e-5} x batch {32, 64} x epochs 5-20 is scored by inner leave-one-subject-out over the 4 development
subjects; the best setting is refit on all 4 development subjects and tested once on the held-out subject.
liver_ncv_pipeline.py writes the job lists, selects settings from inner validation only, and summarises.

Training follows the QVE OCT Liver code: Adam with equal head/backbone learning rate, bf16 autocast, gradient
clipping at 1.0, no augmentation, test with the final-epoch model. Inputs are matched to QVE's pixel budget
(SigLIP2: 560 NaFlex patches = 320x448; DINOv2: fixed 448x322 h x w).

One process = one job:
  --stage inner --outer S --val V --lr L --bs B    train on the 3 other development subjects for 20 epochs,
                                                   record validation accuracy/AUC after every epoch
  --stage refit --outer S --lr L --bs B --epochs E train on the 4 development subjects for E epochs and
                                                   test on S; saves per-image probabilities (scores.npz)

Data layout: <data_root>/livertumor_<channel>/subj<k>/{normal,tumor}/*.png
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comparison_backbones import (BACKBONES, DINOV2_ID, SIGLIP2_ID, forward_dinov2, forward_siglip2,  # noqa: E402
                                  load_dinov2, load_siglip2, make_collate_dinov2, make_collate_siglip2,
                                  set_readout)

CH = {"intensity": "livertumor_intensity", "retardation": "livertumor_retardation",
      "OpticAxis": "livertumor_OpticAxis", "DOPU": "livertumor_DOPU"}
SUBJ = [f"subj{i}" for i in range(1, 6)]


# -----------------------------------------------------------------------------
# From the QVE OCT Liver training code (data, head, one training epoch)
# -----------------------------------------------------------------------------
def seed_everything(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


class SubjectBinaryDataset(Dataset):
    def __init__(self, subject_dir: str, classes=("normal", "tumor")):
        self.subject_dir = Path(subject_dir)
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        items: List[Tuple[str, int]] = []
        for c in self.classes:
            sub = self.subject_dir / c
            if not sub.exists():
                print(f"[WARN] Missing class folder: {sub}"); continue
            for p in sub.rglob("*"):
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    items.append((str(p), self.class_to_idx[c]))
        if not items:
            raise RuntimeError(f"No images found in {subject_dir} under {self.classes}")
        self.items = items

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        path, y = self.items[idx]
        img = Image.open(path).convert("RGB")
        return img, y, path


class ConcatDatasets(Dataset):
    def __init__(self, datasets: List[SubjectBinaryDataset]):
        self.datasets = datasets
        self.index_map = []
        for di, ds in enumerate(datasets):
            for i in range(len(ds)):
                self.index_map.append((di, i))

    def __len__(self): return len(self.index_map)

    def __getitem__(self, idx):
        di, i = self.index_map[idx]
        return self.datasets[di][i]


class LinearHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x): return self.fc(x)


def train_one_epoch(forward, vb, dl_train, head, optimizer, device="cuda", amp=True,
                    epoch=1, total_epochs=1, requires_grad=True):
    head.train()
    vb.train() if requires_grad else vb.eval()
    tot_loss = tot_correct = tot_seen = 0
    use_scaler = amp and device.startswith("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    if use_scaler and dtype == torch.bfloat16:
        use_scaler = False  # bfloat16 does not need gradient scaling
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    pbar = tqdm(dl_train, desc=f"[Epoch {epoch:02d}/{total_epochs:02d}] train", leave=False)
    for pixel_values, aux, y, _paths in pbar:
        pixel_values = pixel_values.to(device, non_blocking=True)
        aux = aux.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=amp and device.startswith("cuda"), dtype=dtype):
            feats = forward(vb, pixel_values, aux, requires_grad=requires_grad)
            logits = head(feats)
            loss = F.cross_entropy(logits, y)
        if torch.isnan(loss) or torch.isinf(loss):
            print("[WARNING] NaN/Inf loss detected, skipping batch")
            continue
        params = [p for p in vb.parameters() if p.requires_grad]
        if use_scaler:
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
            if requires_grad:
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
            if requires_grad:
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
        tot_loss += loss.item() * y.size(0)
        tot_correct += (logits.argmax(dim=1) == y).sum().item()
        tot_seen += y.size(0)
        pbar.set_postfix({"loss": f"{tot_loss / max(1, tot_seen):.4f}",
                          "acc": f"{tot_correct / max(1, tot_seen):.4f}"})
    return {"train_loss": tot_loss / max(1, tot_seen), "train_acc": tot_correct / max(1, tot_seen)}


# -----------------------------------------------------------------------------
def datasets(data_root, channel, subjects, max_items=None):
    ds = [SubjectBinaryDataset(str(Path(data_root) / CH[channel] / s), classes=("normal", "tumor"))
          for s in subjects]
    if max_items:                                        # smoke tests only
        for d in ds:
            d.items = d.items[: max_items // 2] + d.items[-max_items // 2:]
    return ConcatDatasets(ds) if len(ds) > 1 else ds[0]


@torch.no_grad()
def predict(forward, vb, head, dl):
    vb.eval(); head.eval()
    P, Y = [], []
    for pix, aux, y, _ in dl:
        feats = forward(vb, pix.cuda(non_blocking=True), aux.cuda(non_blocking=True))
        logits = head(feats.to(next(head.parameters()).dtype))
        P.append(F.softmax(logits.float(), 1)[:, 1].cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", choices=BACKBONES, required=True)
    ap.add_argument("--data_root", required=True, help="folder containing livertumor_<channel>/")
    ap.add_argument("--stage", choices=["inner", "refit"], required=True)
    ap.add_argument("--channel", choices=list(CH), required=True)
    ap.add_argument("--outer", choices=SUBJ, required=True, help="held-out test subject of this outer fold")
    ap.add_argument("--val", choices=SUBJ, help="inner validation subject (stage inner)")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--bs", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max_num_patches", type=int, default=560, help="SigLIP2 patch budget (= QVE's 150,000 px)")
    ap.add_argument("--img_h", type=int, default=448, help="DINOv2 input height")
    ap.add_argument("--img_w", type=int, default=322, help="DINOv2 input width")
    ap.add_argument("--readout", choices=["mean", "cls"], default="mean", help="DINOv2 readout")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_items", type=int, default=None, help="per-subject cap; smoke tests only")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    dev = [s for s in SUBJ if s != a.outer]
    if a.stage == "inner":
        if a.val not in dev:
            ap.error("--val must be a development subject (not the --outer test subject)")
        train_s, eval_s = [s for s in dev if s != a.val], [a.val]
    else:
        train_s, eval_s = dev, [a.outer]

    seed_everything(a.seed)
    if a.backbone == "siglip2":
        model_id, forward = SIGLIP2_ID, forward_siglip2
        processor, vb = load_siglip2(model_id)
        collate = make_collate_siglip2(processor, a.max_num_patches)
        inputs = dict(max_num_patches=a.max_num_patches)
    else:
        model_id, forward = DINOV2_ID, forward_dinov2
        set_readout(a.readout)
        processor, vb = load_dinov2(model_id)
        collate = make_collate_dinov2(processor, a.img_h, a.img_w)
        inputs = dict(img_h=a.img_h, img_w=a.img_w, readout=a.readout)
    for p in vb.parameters():                            # full fine-tuning
        p.requires_grad = True
    vb.train()
    head = LinearHead(in_dim=vb.config.hidden_size, num_classes=2).cuda()
    optimizer = torch.optim.Adam([
        {"params": head.parameters(), "lr": a.lr},
        {"params": [p for p in vb.parameters() if p.requires_grad], "lr": a.lr},
    ])
    kw = dict(num_workers=a.num_workers, pin_memory=True, collate_fn=collate,
              prefetch_factor=4, persistent_workers=True)
    dl_train = DataLoader(datasets(a.data_root, a.channel, train_s, a.max_items), batch_size=a.bs, shuffle=True, **kw)
    dl_eval = DataLoader(datasets(a.data_root, a.channel, eval_s, a.max_items), batch_size=a.bs, shuffle=False, **kw)

    curve, t0 = [], time.time()
    for ep in range(1, a.epochs + 1):
        st = train_one_epoch(forward, vb, dl_train, head, optimizer, device="cuda", amp=True,
                             epoch=ep, total_epochs=a.epochs, requires_grad=True)
        if a.stage == "inner":
            p, y = predict(forward, vb, head, dl_eval)
            curve.append(dict(epoch=ep, train_loss=st["train_loss"], val_acc=float(((p > .5) == y).mean()),
                              val_auc=float(roc_auc_score(y, p))))
            print(f"[{a.backbone} {a.channel} outer={a.outer} val={a.val} lr={a.lr} bs={a.bs}] ep{ep} "
                  f"val_acc={curve[-1]['val_acc']:.4f}", flush=True)

    res = dict(stage=a.stage, backbone=a.backbone, model=model_id, channel=a.channel, outer=a.outer, val=a.val,
               lr=a.lr, bs=a.bs, epochs=a.epochs, train_subjects=train_s, eval_subjects=eval_s, **inputs,
               minutes=(time.time() - t0) / 60, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
    if a.stage == "inner":
        res["curve"] = curve
    else:
        p, y = predict(forward, vb, head, dl_eval)
        pred = (p > .5).astype(int)
        res.update(accuracy=float((pred == y).mean()), auc=float(roc_auc_score(y, p)),
                   cm=dict(TP=int(((y == 1) & (pred == 1)).sum()), TN=int(((y == 0) & (pred == 0)).sum()),
                           FP=int(((y == 0) & (pred == 1)).sum()), FN=int(((y == 1) & (pred == 0)).sum())))
        np.savez_compressed(out / "scores.npz", prob=p, y=y)
        print(f"[refit {a.backbone} {a.channel} test={a.outer}] acc={res['accuracy']:.4f} auc={res['auc']:.4f}",
              flush=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
