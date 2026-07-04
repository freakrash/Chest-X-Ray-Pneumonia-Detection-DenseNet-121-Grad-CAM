"""Test-set evaluation: AUROC, sensitivity, specificity, confusion matrix, ROC curve.

Usage:
    python -m src.evaluate --data-root ./data --checkpoint checkpoints/best.pt
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (confusion_matrix, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .train import MEAN, STD, build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="figures")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    ds = datasets.ImageFolder(Path(args.data_root) / "test", tf)
    dl = DataLoader(ds, batch_size=32, num_workers=4)

    model = build_model().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    probs, labels = [], []
    with torch.no_grad():
        for x, y in dl:
            out = torch.softmax(model(x.to(device)), dim=1)[:, 1]
            probs.extend(out.cpu().numpy())
            labels.extend(y.numpy())
    probs, labels = np.array(probs), np.array(labels)
    preds = (probs > 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    auroc = roc_auc_score(labels, probs)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    print(f"AUROC:       {auroc:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}  (recall on pneumonia)")
    print(f"Specificity: {specificity:.4f}")
    print(f"Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")

    Path(args.out).mkdir(exist_ok=True)
    fpr, tpr, _ = roc_curve(labels, probs)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"AUROC = {auroc:.3f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Pneumonia detection — ROC")
    plt.legend()
    plt.savefig(Path(args.out) / "roc.png", dpi=150, bbox_inches="tight")
    print(f"Saved {args.out}/roc.png")


if __name__ == "__main__":
    main()
