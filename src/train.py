"""Pneumonia detection from chest X-rays — transfer learning with DenseNet-121.

Dataset: Chest X-Ray Images (Pneumonia), Kermany et al.
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
Expected layout: data/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg

Usage:
    python -m src.train --data-root ./data --epochs 15
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from torchvision import datasets, models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# The validation score that decides which epoch is saved as best.pt.
CHECKPOINT_METRIC = "auroc"


def build_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """DenseNet-121 — the standard backbone for chest X-ray work (CheXNet).

    With `pretrained=True` the ImageNet weights are downloaded by torchvision on
    first use. `pretrained=False` gives a randomly initialised network without
    any download; the tests use it.
    """
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def load_checkpoint(path: "str | Path", device: str) -> nn.Module:
    """Rebuild the network and load a state dict saved by `main()`, in eval mode.

    The network is built with `pretrained=False`: loading is strict, so every
    parameter and buffer is overwritten by the checkpoint, and downloading the
    ImageNet weights first would change nothing. A checkpoint from a different
    architecture or head raises instead of being loaded in part.
    """
    model = build_model(pretrained=False)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def validation_scores(model: nn.Module, loader, device: str) -> dict:
    """AUROC of P(pneumonia) and argmax accuracy over every batch of `loader`.

    AUROC is threshold-free, so it does not reward a model for where its
    probabilities fall relative to 0.5; accuracy is returned for the log only.
    """
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), dim=1)[:, 1].cpu())
        labels.append(y)
    probs, labels = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    if len(set(labels.tolist())) < 2:
        raise ValueError("the validation split needs both classes to compute AUROC")
    return {"auroc": float(roc_auc_score(labels, probs)),
            "accuracy": float(((probs > 0.5) == labels).mean())}


def get_loaders(root: str, batch_size: int):
    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    root = Path(root)
    train_ds = datasets.ImageFolder(root / "train", train_tf)
    val_ds = datasets.ImageFolder(root / "val", eval_tf)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True),
        DataLoader(val_ds, batch_size=batch_size, num_workers=4),
        train_ds,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--out", default="checkpoints")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dl, val_dl, train_ds = get_loaders(args.data_root, args.batch_size)

    # Class weights for imbalance (pneumonia cases outnumber normal ~3:1)
    counts = torch.bincount(torch.tensor(train_ds.targets))
    weights = (counts.sum() / (2.0 * counts)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    Path(args.out).mkdir(exist_ok=True)
    best = float("-inf")  # the first epoch is always saved

    for epoch in range(args.epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
        sched.step()

        scores = validation_scores(model, val_dl, device)
        print(f"epoch {epoch+1:02d} | val AUROC {scores['auroc']:.4f} | val acc {scores['accuracy']:.4f}")
        if scores[CHECKPOINT_METRIC] > best:
            best = scores[CHECKPOINT_METRIC]
            torch.save(model.state_dict(), Path(args.out) / "best.pt")

    print(f"Best val {CHECKPOINT_METRIC.upper()}: {best:.4f}")


if __name__ == "__main__":
    main()
