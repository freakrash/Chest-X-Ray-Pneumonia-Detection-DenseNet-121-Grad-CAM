# Chest X-Ray Pneumonia Detection — DenseNet-121 + Grad-CAM

Binary pneumonia classification from pediatric chest radiographs with transfer learning, clinically meaningful evaluation, and Grad-CAM interpretability.

Dataset: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (Kermany et al., ~5,800 images).

![gradcam](figures/gradcam.png)

## Why this stands out for clinical work

- **DenseNet-121 backbone** — the CheXNet architecture, standard for chest radiography
- **Clinical metrics, not just accuracy** — AUROC, sensitivity, specificity, full confusion matrix (a model that misses pneumonia is far worse than one that over-flags)
- **Class-weighted loss** for the ~3:1 pneumonia:normal imbalance
- **Grad-CAM heatmaps** confirm the model attends to lung opacities rather than image artifacts — the interpretability step clients in healthcare consistently ask for

## Results

| Metric | Test |
|---|---|
| AUROC | _fill in after training_ |
| Sensitivity | _fill in_ |
| Specificity | _fill in_ |

Reported DenseNet baselines on this dataset reach ~0.95+ AUROC.

## Usage

```bash
pip install -r requirements.txt
# Download & extract the Kaggle dataset to ./data (train/val/test/{NORMAL,PNEUMONIA})

python -m src.train    --data-root ./data --epochs 15
python -m src.evaluate --data-root ./data --checkpoint checkpoints/best.pt
python -m src.gradcam  --checkpoint checkpoints/best.pt --images data/test/PNEUMONIA
```

## Structure

```
src/
  train.py     # DenseNet-121 transfer learning, class-weighted loss
  evaluate.py  # AUROC, sensitivity/specificity, ROC curve
  gradcam.py   # Grad-CAM interpretability heatmaps
```

## Notes

Portfolio project on a public research dataset — not a diagnostic device.
