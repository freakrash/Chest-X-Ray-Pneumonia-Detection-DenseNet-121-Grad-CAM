# Chest X-Ray Pneumonia Detection — DenseNet-121 + Grad-CAM

Binary pneumonia classification from pediatric chest radiographs with transfer learning, sensitivity/specificity evaluation, and Grad-CAM heatmaps.

Dataset: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (Kermany et al., ~5,800 images).

**Status: not yet trained; results pending.** This repository holds the training, evaluation and Grad-CAM code only. No completed training run is recorded here yet, so there are no metrics, checkpoints or heatmap figures to show.

## What the code does

- **DenseNet-121 backbone** (the architecture used by CheXNet), initialised from ImageNet weights and fine-tuned end to end with a new two-class head
- **Clinical metrics, not just accuracy** — `src/evaluate.py` reports AUROC, sensitivity, specificity and the confusion matrix on the test split, and saves a ROC curve (a model that misses pneumonia is far worse than one that over-flags)
- **Class-weighted loss** — inverse-frequency class weights computed from the training labels, to counter the pneumonia:normal imbalance
- **Grad-CAM heatmaps** on the last dense block, to check whether a trained model attends to the lung fields rather than image artifacts (tubes, markers, text)

## Results

Pending. No AUROC, sensitivity or specificity is reported because no completed training run exists yet.
The test metrics, the ROC curve and a Grad-CAM figure will be added here once a real training run exists.

Two limits of the current code to keep in mind when results are added:

- Sensitivity and specificity are computed at a fixed probability threshold of 0.5; no operating point is tuned.
- The saved checkpoint is the epoch with the highest validation accuracy, not the highest AUROC or sensitivity.

## Usage

```bash
pip install -r requirements.txt
# Download & extract the Kaggle dataset to ./data (train/val/test/{NORMAL,PNEUMONIA})

python -m src.train    --data-root ./data --epochs 15
python -m src.evaluate --data-root ./data --checkpoint checkpoints/best.pt
python -m src.gradcam  --checkpoint checkpoints/best.pt --images data/test/PNEUMONIA
```

`src.train` downloads the ImageNet DenseNet-121 weights through torchvision on first use and writes `checkpoints/best.pt`. `src.evaluate` writes `figures/roc.png` and `src.gradcam` writes `figures/gradcam.png` (it reads `*.jpeg` files from the given folder).

## Structure

```
src/
  train.py     # DenseNet-121 transfer learning, class-weighted loss
  evaluate.py  # AUROC, sensitivity/specificity, ROC curve
  gradcam.py   # Grad-CAM interpretability heatmaps
```

## Notes

Portfolio project on a public research dataset — not a diagnostic device.
