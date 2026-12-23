"""
CareBot AI - Skin condition CNN (transfer learning on SCIN phone photos)

Fine-tunes an ImageNet-pretrained CNN (torchvision) on the SCIN dataset
prepared by scripts/prepare_scin.py, then exports it to ONNX so the backend
runs it with onnxruntime (no PyTorch/TensorFlow needed at runtime).

Two steps:

  python scripts/train_image_model.py --select-backbone
      Frozen-feature comparison of candidate CNNs (fast): extracts features
      once and fits a logistic-regression probe, reporting val accuracy and
      speed, to choose which network is worth fine-tuning on a CPU.

  python scripts/train_image_model.py --backbone convnext_tiny --extra fitz17k --save
      Full fine-tuning with skin-appropriate augmentation, class-balanced
      sampling, label smoothing, discriminative learning rates, early
      stopping on validation balanced accuracy, temperature calibration and
      test-time augmentation (flip). Evaluates on the held-out test cases at
      image level and case level (a case = up to 3 photos of the same skin).

--extra fitz17k adds the Fitzpatrick17k atlas photos (scripts/prepare_fitzpatrick.py)
to the TRAIN split only; validation/test are always SCIN phone photos.

Outputs (with --save, directory set by --out):
  models/image_model/skin_cnn.onnx
  models/image_model/config.json     classes, preprocessing, temperature, test metrics
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PROCESSED = os.path.join(BASE, "datasets", "scin_processed")
OUT_DIR = os.path.join(BASE, "models", "image_model")
EXTRA_MANIFESTS = {"fitz17k": os.path.join(BASE, "datasets", "fitz17k_processed", "manifest.csv")}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

BACKBONES = {
    # name: (constructor, weights enum, input size, classifier attribute path)
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1, 224),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, 224),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1, 224),
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class SkinImages(Dataset):
    def __init__(self, df, classes, transform):
        self.paths = [os.path.join(BASE, p) for p in df["path"]]
        self.y = [classes.index(l) for l in df["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.y[i]


def eval_transform(size):
    return transforms.Compose([
        transforms.Resize(int(size * 256 / 224)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def train_transform(size):
    # Geometry is free to vary (skin has no canonical orientation); colour is
    # varied only mildly because redness/pigmentation carry diagnostic signal.
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.35, 1.0), ratio=(0.75, 1.33)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.25, contrast=0.2, saturation=0.15, hue=0.02),
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.1)),
    ])


def load_manifest(extra=""):
    df = pd.read_csv(os.path.join(PROCESSED, "manifest.csv"))
    with open(os.path.join(PROCESSED, "classes.json"), encoding="utf-8") as f:
        classes = json.load(f)
    for name in filter(None, extra.split(",")):
        ex = pd.read_csv(EXTRA_MANIFESTS[name])
        assert set(ex["split"]) == {"train"} and set(ex["label"]) <= set(classes)
        df = pd.concat([df, ex], ignore_index=True)
    return df, classes


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------
def build(backbone, n_classes, pretrained=True):
    ctor, weights, size = BACKBONES[backbone]
    net = ctor(weights=weights if pretrained else None)
    if backbone.startswith("efficientnet"):
        head_in = net.classifier[1].in_features
        net.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(head_in, n_classes))
        head = net.classifier
    elif backbone == "resnet50":
        head_in = net.fc.in_features
        net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(head_in, n_classes))
        head = net.fc
    else:  # convnext
        head_in = net.classifier[2].in_features
        net.classifier[2] = nn.Sequential(nn.Dropout(0.3), nn.Linear(head_in, n_classes))
        head = net.classifier
    return net, head, size


def features_of(backbone):
    """Backbone with the classification layer replaced by identity."""
    ctor, weights, size = BACKBONES[backbone]
    net = ctor(weights=weights)
    if backbone.startswith("efficientnet"):
        net.classifier = nn.Identity()
    elif backbone == "resnet50":
        net.fc = nn.Identity()
    else:
        net.classifier[2] = nn.Identity()
    return net.eval(), size


@torch.no_grad()
def predict_logits(net, loader, tta=True):
    net.eval()
    out, ys = [], []
    for x, y in loader:
        logits = net(x)
        if tta:
            logits = (logits + net(torch.flip(x, dims=[3]))) / 2
        out.append(logits)
        ys.append(y)
    return torch.cat(out), torch.cat(ys)


def metrics(proba, y, n_classes):
    pred = proba.argmax(1)
    top3 = proba.topk(min(3, n_classes), 1).indices
    recalls = [float((pred[y == c] == c).float().mean()) for c in range(n_classes) if (y == c).any()]
    return {
        "top1": float((pred == y).float().mean()),
        "top3": float((top3 == y[:, None]).any(1).float().mean()),
        "balanced_accuracy": float(np.mean(recalls)),
    }


def case_level(proba, y, case_ids):
    df = pd.DataFrame(proba.numpy())
    df["case"] = case_ids
    df["y"] = y.numpy()
    g = df.groupby("case")
    return torch.tensor(g.mean(numeric_only=True).drop(columns="y").values), torch.tensor(g["y"].first().values)


def fit_temperature(logits, y):
    best_t, best = 1.0, float("inf")
    for t in np.exp(np.linspace(np.log(0.3), np.log(4.0), 80)):
        nll = float(F.cross_entropy(logits / t, y))
        if nll < best:
            best_t, best = float(t), nll
    return best_t


# ---------------------------------------------------------------------------
# Step 1: backbone selection with frozen features
# ---------------------------------------------------------------------------
def select_backbone(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    df, classes = load_manifest()
    tr, va = df[df.split == "train"], df[df.split == "val"]
    for name in args.candidates.split(","):
        net, size = features_of(name)
        t0 = time.time()
        feats = {}
        for split_name, part in (("train", tr), ("val", va)):
            dl = DataLoader(SkinImages(part, classes, eval_transform(size)), batch_size=32, num_workers=args.workers)
            with torch.no_grad():
                feats[split_name] = (torch.cat([net(x) for x, _ in dl]).numpy(),
                                     np.array([classes.index(l) for l in part["label"]]))
        secs = time.time() - t0
        scaler = StandardScaler().fit(feats["train"][0])
        clf = LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced")
        clf.fit(scaler.transform(feats["train"][0]), feats["train"][1])
        proba = torch.tensor(clf.predict_proba(scaler.transform(feats["val"][0])))
        m = metrics(proba, torch.tensor(feats["val"][1]), len(classes))
        n_params = sum(p.numel() for p in net.parameters()) / 1e6
        print(f"{name:16s} params {n_params:5.1f}M  feature pass {secs / (len(tr) + len(va)) * 1000:5.1f} ms/img | "
              f"val top1 {m['top1']:.3f} top3 {m['top3']:.3f} balanced {m['balanced_accuracy']:.3f}", flush=True)


# ---------------------------------------------------------------------------
# Step 2: fine-tuning
# ---------------------------------------------------------------------------
def train(args):
    torch.manual_seed(args.seed)
    df, classes = load_manifest(args.extra)
    n_cls = len(classes)
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    net, head, size = build(args.backbone, n_cls)

    # Class-balanced sampling (square-root weighting: helps rare classes
    # without oversampling 100-image classes 8x).
    counts = tr["label"].value_counts()
    weights = tr["label"].map(lambda l: 1.0 / np.sqrt(counts[l])).values
    sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), num_samples=len(tr), replacement=True)
    dl_tr = DataLoader(SkinImages(tr, classes, train_transform(size)), batch_size=args.batch, sampler=sampler,
                       num_workers=args.workers, persistent_workers=args.workers > 0, drop_last=True)
    dl_va = DataLoader(SkinImages(va, classes, eval_transform(size)), batch_size=64, num_workers=args.workers)
    dl_te = DataLoader(SkinImages(te, classes, eval_transform(size)), batch_size=64, num_workers=args.workers)

    head_params = list(head.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in net.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr * 0.1},
        {"params": head_params, "lr": args.lr},
    ], weight_decay=0.05)
    steps = args.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * 0.1, args.lr], total_steps=steps,
                                                pct_start=0.15)

    print(f"Fine-tuning {args.backbone} on {len(tr)} images ({tr.case_id.nunique()} cases), "
          f"{n_cls} classes, {args.epochs} epochs", flush=True)
    best, best_state, patience = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        net.train()
        t0, tot = time.time(), 0.0
        for x, y in dl_tr:
            loss = F.cross_entropy(net(x), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        logits, y = predict_logits(net, dl_va, tta=False)
        m = metrics(F.softmax(logits, 1), y, n_cls)
        flag = ""
        if m["balanced_accuracy"] > best:
            best, flag, patience = m["balanced_accuracy"], " *", 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            patience += 1
        print(f"epoch {epoch:2d} loss {tot / len(dl_tr):.3f} | val top1 {m['top1']:.3f} top3 {m['top3']:.3f} "
              f"balanced {m['balanced_accuracy']:.3f} ({time.time() - t0:.0f}s){flag}", flush=True)
        if patience >= args.patience:
            print("early stop")
            break

    net.load_state_dict(best_state)
    val_logits, val_y = predict_logits(net, dl_va, tta=True)
    T = fit_temperature(val_logits, val_y)
    test_logits, test_y = predict_logits(net, dl_te, tta=True)
    proba = F.softmax(test_logits / T, 1)
    img_m = metrics(proba, test_y, n_cls)
    cp, cy = case_level(proba, test_y, te["case_id"].values)
    case_m = metrics(cp, cy, n_cls)
    per_class = {c: float((proba.argmax(1)[test_y == i] == i).float().mean())
                 for i, c in enumerate(classes) if (test_y == i).any()}

    print(f"\nTemperature T={T:.2f}")
    print(f"TEST image-level: top1 {img_m['top1']:.3f}  top3 {img_m['top3']:.3f}  balanced {img_m['balanced_accuracy']:.3f}"
          f"  ({len(te)} images)")
    print(f"TEST case-level : top1 {case_m['top1']:.3f}  top3 {case_m['top3']:.3f}  balanced {case_m['balanced_accuracy']:.3f}"
          f"  ({len(cy)} cases)")
    print("per-class recall (test images):")
    for c, r in sorted(per_class.items(), key=lambda kv: -kv[1]):
        print(f"  {c:32s} {r:.2f}  (n={int((test_y == classes.index(c)).sum())})")

    if not args.save:
        print("\n(not saved; re-run with --save to export the ONNX model)")
        return

    out_dir = os.path.join(BASE, args.out)
    os.makedirs(out_dir, exist_ok=True)
    net.eval()
    onnx_path = os.path.join(out_dir, "skin_cnn.onnx")
    torch.onnx.export(net, torch.randn(1, 3, size, size), onnx_path, input_names=["image"],
                      output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "backbone": args.backbone,
            "classes": classes,
            "input_size": size,
            "resize": int(size * 256 / 224),
            "mean": MEAN, "std": STD,
            "temperature": T,
            "dataset": "SCIN (Google Research, 2024) - smartphone photos, dermatologist labels"
                       + (f"; extra training photos: {args.extra}" if args.extra else ""),
            "train_images_by_source": tr["source"].fillna("scin").value_counts().to_dict(),
            "n_train_images": len(tr), "n_val_images": len(va), "n_test_images": len(te),
            "test_image_level": img_m, "test_case_level": case_m, "test_per_class_recall": per_class,
            "training": {k: v for k, v in vars(args).items() if k not in ("save", "select_backbone")},
        }, f, indent=2)
    print(f"\nSaved {os.path.relpath(onnx_path, BASE)} and config.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--select-backbone", action="store_true")
    ap.add_argument("--candidates", default="efficientnet_b0,resnet50,convnext_tiny")
    ap.add_argument("--backbone", default="convnext_tiny", choices=list(BACKBONES))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra", default="", help="comma list of extra train-only datasets, e.g. fitz17k")
    ap.add_argument("--out", default="models/image_model", help="output directory (relative to project)")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - args.workers))
    select_backbone(args) if args.select_backbone else train(args)


if __name__ == "__main__":
    main()
