"""End-to-end tests of the two command-line scripts, `src.evaluate` and `src.gradcam`.

No dataset, trained checkpoint or weight download is needed: a few random JPEGs
are written in the folder layout the scripts expect
(`<data-root>/test/{NORMAL,PNEUMONIA}/*.jpeg`), a randomly initialised
DenseNet-121 is saved the way `src.train` saves `best.pt`, and each script's
`main()` is run on them with the arguments it would get on the command line.
The tests check that the scripts run through, write their figures and report
numbers that agree with the folder and with the loaded model. With a random
model nothing can be said about how good the numbers are.
"""

import matplotlib
import numpy as np
import pytest
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import datasets, transforms

matplotlib.use("Agg")   # the scripts only write figure files; no display is needed

from src import evaluate, gradcam
from src.train import MEAN, STD, build_model, load_checkpoint

N_NORMAL, N_PNEUMONIA = 3, 4   # unequal, so the two folders can be told apart
SIZE = 64                      # the scripts resize every image to 224 x 224

EVAL_TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                              transforms.Normalize(MEAN, STD)])   # as in both scripts


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    """`<root>/test/{NORMAL,PNEUMONIA}/*.jpeg` with random greyscale images."""
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    for name, count in (("NORMAL", N_NORMAL), ("PNEUMONIA", N_PNEUMONIA)):
        folder = root / "test" / name
        folder.mkdir(parents=True)
        for i in range(count):
            pixels = rng.integers(0, 256, size=(SIZE, SIZE), dtype=np.uint8)
            Image.fromarray(pixels, mode="L").save(folder / f"{name.lower()}_{i}.jpeg")
    return root


def predict_one_by_one(model, data_root):
    """logit(pneumonia) - logit(normal) and P(pneumonia) of every test image,
    one image at a time, with the labels.

    The images come in ImageFolder order: the NORMAL folder (label 0) first,
    then PNEUMONIA (label 1), each sorted by file name.
    """
    ds = datasets.ImageFolder(data_root / "test", EVAL_TF)
    margins, probs = [], []
    with torch.no_grad():
        for x, _ in ds:
            logits = model(x.unsqueeze(0))[0]
            margins.append((logits[1] - logits[0]).item())
            probs.append(torch.softmax(logits, dim=0)[1].item())
    return np.array(margins), np.array(probs), np.array(ds.targets)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory, data_root):
    """A randomly initialised network saved the way src/train.py saves best.pt.

    A freshly initialised network gives every image nearly the same
    P(pneumonia), all on one side of 0.5, which would leave the 0.5 threshold
    of `src.evaluate` untested. The bias of the pneumonia logit is therefore
    shifted so that four test images score above 0.5 and three below.
    """
    torch.manual_seed(0)
    model = build_model(pretrained=False).eval()
    margins, _, _ = predict_one_by_one(model, data_root)
    ordered = np.sort(margins)
    shift = (ordered[N_NORMAL - 1] + ordered[N_NORMAL]) / 2   # between the 3rd and 4th
    with torch.no_grad():
        model.classifier.bias[1] -= shift
    margins, _, _ = predict_one_by_one(model, data_root)
    assert (margins > 0).sum() == N_PNEUMONIA and (margins < 0).sum() == N_NORMAL

    path = tmp_path_factory.mktemp("checkpoints") / "best.pt"
    torch.save(model.state_dict(), path)
    return path


@pytest.fixture
def empty_torch_home(tmp_path, monkeypatch):
    """Send any torchvision weight download to a folder that must stay absent."""
    home = tmp_path / "torch_home"
    monkeypatch.setenv("TORCH_HOME", str(home))
    return home


def run_evaluate(data_root, checkpoint, out):
    return evaluate.main(["--data-root", str(data_root), "--checkpoint", str(checkpoint),
                          "--out", str(out), "--num-workers", "0"])


def run_gradcam(checkpoint, folder, n, out):
    return gradcam.main(["--checkpoint", str(checkpoint), "--images", str(folder),
                         "--n", str(n), "--out", str(out)])


def expected_probabilities(data_root, checkpoint):
    """P(pneumonia) of every test image from the saved checkpoint, with the labels."""
    _, probs, labels = predict_one_by_one(load_checkpoint(checkpoint, "cpu"), data_root)
    return probs, labels


def assert_is_png(path):
    assert path.is_file(), path
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.width > 0 and image.height > 0


# --- src.evaluate ------------------------------------------------------------

def test_evaluate_runs_end_to_end_and_saves_the_roc_curve(
        data_root, checkpoint, tmp_path, empty_torch_home, capsys):
    out = tmp_path / "figures"
    metrics = run_evaluate(data_root, checkpoint, out)

    assert_is_png(out / "roc.png")
    assert not empty_torch_home.exists(), "the script downloaded weights"

    printed = capsys.readouterr().out
    assert f"AUROC:       {metrics['auroc']:.4f}" in printed
    assert (f"Confusion matrix: TN={metrics['tn']} FP={metrics['fp']} "
            f"FN={metrics['fn']} TP={metrics['tp']}") in printed
    assert f"Saved {out}/roc.png" in printed


def test_evaluate_counts_every_image_under_its_folder_label(data_root, checkpoint, tmp_path):
    # ImageFolder numbers the classes alphabetically (NORMAL = 0, PNEUMONIA = 1)
    # and the script takes label 1 as positive, so every PNEUMONIA image must
    # land in the TP + FN row and every NORMAL image in the TN + FP row.
    metrics = run_evaluate(data_root, checkpoint, tmp_path / "figures")

    assert metrics["tp"] + metrics["fn"] == N_PNEUMONIA
    assert metrics["tn"] + metrics["fp"] == N_NORMAL
    assert metrics["sensitivity"] == pytest.approx(metrics["tp"] / N_PNEUMONIA)
    assert metrics["specificity"] == pytest.approx(metrics["tn"] / N_NORMAL)
    assert 0.0 <= metrics["auroc"] <= 1.0


def test_evaluate_reports_the_metrics_of_the_loaded_model_at_threshold_half(
        data_root, checkpoint, tmp_path):
    # The same numbers computed without the script's DataLoader: one image at a
    # time, P(pneumonia) = softmax column 1, positive when it exceeds 0.5. The
    # checkpoint puts four images above the threshold and three below, so both
    # predicted classes occur and the threshold is exercised.
    probs, labels = expected_probabilities(data_root, checkpoint)
    preds = probs > 0.5
    assert 0 < preds.sum() < len(preds)
    expected = {
        "tn": int(((preds == 0) & (labels == 0)).sum()),
        "fp": int(((preds == 1) & (labels == 0)).sum()),
        "fn": int(((preds == 0) & (labels == 1)).sum()),
        "tp": int(((preds == 1) & (labels == 1)).sum()),
    }
    assert sum(expected.values()) == N_NORMAL + N_PNEUMONIA

    metrics = run_evaluate(data_root, checkpoint, tmp_path / "figures")

    assert {k: metrics[k] for k in expected} == expected
    assert metrics["auroc"] == pytest.approx(roc_auc_score(labels, probs), abs=1e-6)


def test_evaluate_creates_a_nested_output_folder(data_root, checkpoint, tmp_path):
    # --out figures/run1 where `figures` does not exist yet: mkdir without
    # parents=True raised FileNotFoundError after the whole test split had been
    # evaluated, so the printed metrics were the only output of the run.
    out = tmp_path / "figures" / "run1"
    assert not out.parent.exists()

    metrics = run_evaluate(data_root, checkpoint, out)

    assert_is_png(out / "roc.png")
    assert metrics["tp"] + metrics["fn"] == N_PNEUMONIA


def test_evaluate_writes_into_an_output_folder_that_already_exists(
        data_root, checkpoint, tmp_path):
    # A second run with the same --out must not fail on the existing folder,
    # and must leave the other files in it alone.
    out = tmp_path / "figures" / "run1"
    out.mkdir(parents=True)
    other = out / "notes.txt"
    other.write_text("kept")

    run_evaluate(data_root, checkpoint, out)

    assert_is_png(out / "roc.png")
    assert other.read_text() == "kept"


# --- src.gradcam -------------------------------------------------------------

def test_gradcam_draws_the_first_n_images_and_saves_the_figure(
        data_root, checkpoint, tmp_path, empty_torch_home, capsys):
    folder = data_root / "test" / "PNEUMONIA"
    out = tmp_path / "figures"
    drawn = run_gradcam(checkpoint, folder, n=2, out=out)

    assert_is_png(out / "gradcam.png")
    assert not empty_torch_home.exists(), "the script downloaded weights"
    assert [path for path, _ in drawn] == sorted(folder.glob("*.jpeg"))[:2]
    assert f"Saved {out / 'gradcam.png'}" in capsys.readouterr().out


def test_gradcam_shows_the_probability_of_the_loaded_model_over_each_image(
        data_root, checkpoint, tmp_path):
    # The P(pneumonia) written over each heatmap comes from the same checkpoint
    # and transform as the evaluation, so it must equal the per-image value.
    probs, labels = expected_probabilities(data_root, checkpoint)
    pneumonia_probs = probs[labels == 1]   # in sorted file-name order

    drawn = run_gradcam(checkpoint, data_root / "test" / "PNEUMONIA",
                        n=N_PNEUMONIA, out=tmp_path / "figures")

    assert len(drawn) == N_PNEUMONIA
    np.testing.assert_allclose([prob for _, prob in drawn], pneumonia_probs, atol=1e-6)
    assert all(0.0 <= prob <= 1.0 for _, prob in drawn)


def test_gradcam_labels_an_all_zero_map_instead_of_drawing_it_silently(
        data_root, checkpoint, tmp_path, monkeypatch, capsys):
    # A random network rarely gives an all-zero map for every image, so the raw
    # map is replaced by zeros, as Grad-CAM returns when no region supports the
    # class. The script must still draw the figure, keep the probabilities, and
    # say for each image that its map is empty.
    monkeypatch.setattr(gradcam.GradCAM, "raw",
                        lambda self, x, class_idx=1: np.zeros(x.shape[2:], dtype=np.float32))
    folder = data_root / "test" / "PNEUMONIA"
    out = tmp_path / "figures"
    drawn = run_gradcam(checkpoint, folder, n=2, out=out)

    assert_is_png(out / "gradcam.png")
    assert len(drawn) == 2
    printed = capsys.readouterr().out
    for path, _ in drawn:
        assert f"{path.name}: Grad-CAM: all zero (no region supports pneumonia)" in printed


def test_gradcam_prints_nothing_extra_for_a_varying_map(
        data_root, checkpoint, tmp_path, monkeypatch, capsys):
    ramp = np.tile(np.linspace(0.0, 1.0, 224, dtype=np.float32), (224, 1))
    monkeypatch.setattr(gradcam.GradCAM, "raw", lambda self, x, class_idx=1: ramp)
    out = tmp_path / "figures"
    run_gradcam(checkpoint, data_root / "test" / "PNEUMONIA", n=2, out=out)

    printed = capsys.readouterr().out
    assert "Grad-CAM:" not in printed
    assert f"Saved {out / 'gradcam.png'}" in printed


def test_gradcam_creates_a_nested_output_folder(data_root, checkpoint, tmp_path):
    # As for src.evaluate: --out figures/run1 must work when `figures` does not
    # exist yet.
    folder = data_root / "test" / "PNEUMONIA"
    out = tmp_path / "figures" / "run1"
    assert not out.parent.exists()

    drawn = run_gradcam(checkpoint, folder, n=2, out=out)

    assert_is_png(out / "gradcam.png")
    assert len(drawn) == 2


def test_gradcam_leaves_no_nested_output_folder_behind_when_the_input_is_refused(
        checkpoint, tmp_path):
    # The input checks run before the output folder is made, so a refused run
    # must not leave `figures/` or `figures/run1/` behind either.
    out = tmp_path / "figures" / "run1"

    with pytest.raises(FileNotFoundError, match="image folder not found"):
        run_gradcam(checkpoint, tmp_path / "no_such_folder", n=4, out=out)
    assert not out.parent.exists()


# --- src.gradcam: the edges of --n and --images ------------------------------

def test_gradcam_draws_a_single_image_with_n_1(data_root, checkpoint, tmp_path):
    # With one column, plt.subplots(2, 1) returns a one-dimensional axes array
    # unless squeeze=False is passed, and the script indexes axes[row, column].
    folder = data_root / "test" / "PNEUMONIA"
    out = tmp_path / "figures"
    drawn = run_gradcam(checkpoint, folder, n=1, out=out)

    assert_is_png(out / "gradcam.png")
    assert [path for path, _ in drawn] == sorted(folder.glob("*.jpeg"))[:1]


def test_gradcam_draws_every_image_when_n_exceeds_the_folder(data_root, checkpoint, tmp_path):
    folder = data_root / "test" / "NORMAL"
    drawn = run_gradcam(checkpoint, folder, n=N_NORMAL + 5, out=tmp_path / "figures")

    assert [path for path, _ in drawn] == sorted(folder.glob("*.jpeg"))
    assert len(drawn) == N_NORMAL


@pytest.mark.parametrize("contents", ["nothing", "other extensions"])
def test_gradcam_refuses_a_folder_without_jpeg_files(checkpoint, tmp_path, contents):
    # A folder without *.jpeg files used to reach matplotlib, which failed with
    # "Number of columns must be a positive integer, not 0". Files with other
    # extensions do not count: the script reads *.jpeg only (the Kaggle layout).
    folder = tmp_path / "images"
    folder.mkdir()
    if contents == "other extensions":
        for name in ("scan.jpg", "scan.png"):
            Image.fromarray(np.zeros((SIZE, SIZE), dtype=np.uint8), mode="L").save(folder / name)
    out = tmp_path / "figures"

    with pytest.raises(FileNotFoundError, match=r"no \*\.jpeg file in "):
        run_gradcam(checkpoint, folder, n=4, out=out)
    assert not out.exists(), "the script created the output folder before failing"


def test_gradcam_refuses_a_missing_image_folder(checkpoint, tmp_path):
    # Path.glob on a folder that does not exist yields nothing without an error,
    # so a mistyped --images used to fail the same way as an empty folder.
    folder = tmp_path / "no_such_folder"
    out = tmp_path / "figures"

    with pytest.raises(FileNotFoundError, match="image folder not found"):
        run_gradcam(checkpoint, folder, n=4, out=out)
    assert not out.exists()


@pytest.mark.parametrize("n", [0, -1])
def test_gradcam_refuses_n_below_1(data_root, checkpoint, tmp_path, n, capsys):
    # --n 0 used to reach matplotlib with zero columns, and a negative --n
    # silently dropped images from the end of the list (paths[:-1]).
    out = tmp_path / "figures"

    with pytest.raises(SystemExit) as exit_info:
        run_gradcam(checkpoint, data_root / "test" / "PNEUMONIA", n=n, out=out)
    assert exit_info.value.code == 2            # argparse's usage error
    assert "--n" in capsys.readouterr().err
    assert not out.exists()


def test_evaluate_uses_and_reports_the_stated_threshold(data_root, checkpoint, tmp_path, capsys):
    probs, labels = expected_probabilities(data_root, checkpoint)
    # Midway between the second- and third-lowest probability, so that rounding
    # differences between batched and one-by-one inference cannot flip an image.
    lo, hi = np.sort(probs)[1:3]
    assert hi - lo > 1e-4
    threshold = float((lo + hi) / 2)
    assert threshold != 0.5
    preds = probs > threshold
    expected_sensitivity = (preds & (labels == 1)).sum() / (labels == 1).sum()
    expected_specificity = (~preds & (labels == 0)).sum() / (labels == 0).sum()

    metrics = evaluate.main(["--data-root", str(data_root), "--checkpoint", str(checkpoint),
                             "--out", str(tmp_path / "figures"), "--num-workers", "0",
                             "--threshold", str(threshold)])

    assert metrics["threshold"] == threshold
    assert metrics["sensitivity"] == pytest.approx(expected_sensitivity)
    assert metrics["specificity"] == pytest.approx(expected_specificity)
    assert f"P(pneumonia) > {threshold:.4f}" in capsys.readouterr().out


def test_evaluate_reports_threshold_half_by_default(data_root, checkpoint, tmp_path, capsys):
    metrics = run_evaluate(data_root, checkpoint, tmp_path / "figures")
    assert metrics["threshold"] == 0.5
    assert "P(pneumonia) > 0.5000" in capsys.readouterr().out


@pytest.mark.parametrize("threshold", ["0", "1", "-0.2", "1.5"])
def test_evaluate_refuses_a_threshold_outside_0_1(data_root, checkpoint, tmp_path, threshold):
    with pytest.raises(SystemExit) as exit_info:
        evaluate.main(["--data-root", str(data_root), "--checkpoint", str(checkpoint),
                       "--out", str(tmp_path / "figures"), "--threshold", threshold])
    assert exit_info.value.code == 2
    assert not (tmp_path / "figures").exists()
