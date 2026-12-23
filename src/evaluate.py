"""Test-set evaluation: AUROC, sensitivity, specificity, confusion matrix, ROC curve.

Usage:
    python -m src.evaluate --data-root ./data --checkpoint checkpoints/best.pt

`main()` also takes its arguments as a list, so the script can be run from a
test, and returns the metrics it prints.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (confusion_matrix, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .train import MEAN, STD, load_checkpoint


def main(argv=None) -> dict:
    """Evaluate the checkpoint on `<data-root>/test` and save the ROC curve.

    `argv` is the list of command-line arguments; `None` means `sys.argv[1:]`.
    Returns the reported metrics: `threshold`, `auroc`, `sensitivity`,
    `specificity` and the confusion-matrix counts `tn`, `fp`, `fn`, `tp`.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="figures")
    p.add_argument("--num-workers", type=int, default=4,
                   help="DataLoader worker processes; 0 loads the images in the main process")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="operating point: an image counts as pneumonia when P(pneumonia) "
                        "exceeds this value (strictly between 0 and 1)")
    args = p.parse_args(argv)
    if not 0.0 < args.threshold < 1.0:
        p.error("--threshold must be strictly between 0 and 1")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    ds = datasets.ImageFolder(Path(args.data_root) / "test", tf)
    dl = DataLoader(ds, batch_size=32, num_workers=args.num_workers)

    model = load_checkpoint(args.checkpoint, device)

    probs, labels = [], []
    with torch.no_grad():
        for x, y in dl:
            out = torch.softmax(model(x.to(device)), dim=1)[:, 1]
            probs.extend(out.cpu().numpy())
            labels.extend(y.numpy())
    probs, labels = np.array(probs), np.array(labels)
    preds = (probs > args.threshold).astype(int)

    tn, fp, fn, tp = (int(v) for v in confusion_matrix(labels, preds).ravel())
    auroc = roc_auc_score(labels, probs)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    print(f"AUROC:       {auroc:.4f}")
    print(f"Operating point: P(pneumonia) > {args.threshold:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}  (recall on pneumonia)")
    print(f"Specificity: {specificity:.4f}")
    print(f"Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")

    # parents=True: --out may be a nested folder such as figures/run1.
    Path(args.out).mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(labels, probs)
    fig = plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"AUROC = {auroc:.3f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Pneumonia detection — ROC")
    plt.legend()
    plt.savefig(Path(args.out) / "roc.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out}/roc.png")

    return {"threshold": args.threshold, "auroc": float(auroc), "sensitivity": float(sensitivity),
            "specificity": float(specificity), "tn": tn, "fp": fp, "fn": fn, "tp": tp}


if __name__ == "__main__":
    main()
