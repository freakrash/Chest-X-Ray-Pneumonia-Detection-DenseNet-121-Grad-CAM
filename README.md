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

- Sensitivity and specificity are reported at a stated operating point: an image counts as pneumonia when P(pneumonia) exceeds `--threshold` (default 0.5), and `src/evaluate.py` prints the threshold with the results. No threshold is tuned automatically. If one is chosen, choose it on the validation split before looking at the test split; a threshold read off the test ROC makes the test sensitivity and specificity optimistic.
- The saved checkpoint is the epoch with the highest validation AUROC (accuracy is still printed each epoch). The Kaggle validation split has only 16 images, so this choice is noisy, and AUROC needs both classes in it (the script stops with a clear error otherwise).

## Usage

```bash
pip install -r requirements.txt
# Download & extract the Kaggle dataset to ./data (train/val/test/{NORMAL,PNEUMONIA})

python -m src.train    --data-root ./data --epochs 15
python -m src.evaluate --data-root ./data --checkpoint checkpoints/best.pt   # add --threshold 0.3 for another operating point
python -m src.gradcam  --checkpoint checkpoints/best.pt --images data/test/PNEUMONIA
```

`src.train` downloads the ImageNet DenseNet-121 weights through torchvision on first use and writes `checkpoints/best.pt`. `src.evaluate` and `src.gradcam` rebuild the network without that download and take every weight from the checkpoint (`load_checkpoint` in `src/train.py`; a checkpoint that does not fit the network is refused). `src.evaluate` writes `figures/roc.png`. `src.gradcam` writes `figures/gradcam.png` (`--out` names another folder for either script, which is created with any missing parent folders, e.g. `--out figures/run1`), drawn from the first `--n` (default 4) `*.jpeg` files of the given folder in name order, or all of them if there are fewer, with P(pneumonia) over each image and a title over each heatmap. Grad-CAM keeps only regions that raise the pneumonia logit, so when none does the map is zero everywhere; such a map, and a constant one, would rescale to an empty overlay that looks like a real heatmap, so the heatmap is titled "all zero" or "constant" instead and the script prints the file name with that note. It stops with a clear error, writing nothing, if the folder does not exist or holds no `*.jpeg` file, and `--n` must be at least 1. `src.evaluate` loads the test split with 4 DataLoader worker processes; `--num-workers 0` loads it in the main process. Both scripts can also be called from Python: `main()` takes the command-line arguments as a list and returns what it reports (`src.evaluate` the metrics, `src.gradcam` the images drawn with their P(pneumonia)).

## Tests

[![tests](https://github.com/freakrash/Chest-X-Ray-Pneumonia-Detection-DenseNet-121-Grad-CAM/actions/workflows/tests.yml/badge.svg)](https://github.com/freakrash/Chest-X-Ray-Pneumonia-Detection-DenseNet-121-Grad-CAM/actions/workflows/tests.yml)

```bash
pip install pytest
pytest
```

The same tests run on every push through GitHub Actions (`.github/workflows/tests.yml`, Python 3.11, CPU only).

`tests/test_gradcam.py` checks the Grad-CAM code without a dataset, a checkpoint or a weight download. On a two-channel toy network the heatmap is compared with a hand-computed map. On a randomly initialised DenseNet-121 and a random image it checks that the heatmap has the size of the input, lies in [0, 1] and is not constant. The unscaled map is checked against the hand-computed values too, and an all-zero, a constant and a varying map are each given the right title. These tests show that the computation is correct; they say nothing about where a trained model looks.

`tests/test_checkpoint.py` saves a randomly initialised DenseNet-121 the way `src.train` saves `best.pt` and loads it back with `load_checkpoint`: every parameter and buffer equals the saved one, the model is in eval mode and gives the same outputs, no ImageNet weights are requested, and a checkpoint with a different head or a missing weight is refused.

`tests/test_scripts.py` runs `src.evaluate` and `src.gradcam` end to end on a temporary folder of random JPEGs in the expected layout and a randomly initialised DenseNet-121 saved the same way: both scripts run through on the CPU, write `roc.png` and `gradcam.png`, and download nothing. The confusion-matrix counts, sensitivity, specificity and AUROC reported by `src.evaluate` are checked against the same quantities computed one image at a time from the loaded model (its classifier bias is shifted so that predictions fall on both sides of the 0.5 threshold), and the P(pneumonia) shown over each Grad-CAM heatmap is checked against the same per-image values. The edges of `src.gradcam` are covered too: a single image (`--n 1`) is drawn, `--n` beyond the number of files draws every file, and a missing folder, a folder without `*.jpeg` files and `--n` below 1 are refused with a clear message before anything is written. Both scripts are also run with a two-level `--out` whose parent folder does not exist, and `src.evaluate` with one that already holds another file. With an all-zero map the script still draws the figure and reports every image it occurs in; a varying map adds no such note. `tests/test_validation.py` checks the validation scores that choose the checkpoint against hand-computed AUROC and accuracy, using fixed probabilities and no images: a model that ranks every case correctly but calls them all normal (accuracy 0.5, AUROC 1) is preferred over one with higher accuracy but a misranked pair (accuracy 0.75, AUROC 0.75). `src.evaluate` is also run with a threshold other than 0.5, and thresholds of 0, 1 or outside that range are refused. The training loop itself has no end-to-end test yet.

## Structure

```
src/
  train.py     # DenseNet-121 transfer learning, class-weighted loss
  evaluate.py  # AUROC, sensitivity/specificity, ROC curve
  gradcam.py   # Grad-CAM interpretability heatmaps
tests/
  test_gradcam.py     # Known-value and shape/range tests for Grad-CAM
  test_checkpoint.py  # Checkpoint loading: exact weights, eval mode, no download
  test_scripts.py     # End-to-end run of evaluate.py and gradcam.py on random JPEGs
```

## Notes

Portfolio project on a public research dataset — not a diagnostic device.
