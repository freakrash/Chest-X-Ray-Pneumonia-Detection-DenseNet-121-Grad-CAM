"""Grad-CAM heatmaps — show WHERE the model looks when predicting pneumonia.

Interpretability is essential for clinical ML: radiologists need to verify
the model attends to pathology, not artifacts (tubes, markers, text).

Usage:
    python -m src.gradcam --checkpoint checkpoints/best.pt \
        --images data/test/PNEUMONIA --n 4 --out figures

`main()` also takes its arguments as a list, so the script can be run from a
test, and returns the images it drew with their predicted probabilities.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .train import MEAN, STD, load_checkpoint


class GradCAM:
    """Grad-CAM for one image and one class (Selvaraju et al., 2017).

    A forward hook keeps the output of `target_layer` (the activations, with
    their autograd graph), and the gradient of the class logit with respect to
    those activations is taken with `torch.autograd.grad`. Nothing is written
    into the parameters' `.grad`, so no `zero_grad()` is needed, and no module
    backward hook is used: a full backward hook on the target layer warns
    whenever the layer's input needs no gradient (a first layer fed with the
    image), even though its `grad_output` is correct. Gradients are enabled
    inside `__call__`, so it can be called from a `torch.no_grad()` block.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self._activations = None
        target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inp, out):
        self._activations = out

    def __call__(self, x: torch.Tensor, class_idx: int = 1) -> np.ndarray:
        """The Grad-CAM map at the input size, rescaled to [0, 1] by `rescale`.

        A map that is zero (or constant) everywhere comes back as all zeros, the
        same as a map with no support at all; use `raw` and `describe_map` to
        tell such a map apart from a real one.
        """
        return rescale(self.raw(x, class_idx))

    def raw(self, x: torch.Tensor, class_idx: int = 1) -> np.ndarray:
        """The Grad-CAM map at the input size before rescaling: non-negative,
        and exactly 0 at every pixel when no region supports `class_idx`."""
        self._activations = None
        with torch.enable_grad():
            logits = self.model(x)
            activations, self._activations = self._activations, None
            if activations is None:
                raise RuntimeError("the target layer was not run in the forward pass")
            if not activations.requires_grad:
                raise RuntimeError(
                    "the output of the target layer does not require a gradient "
                    "(its parameters and input are all frozen), so Grad-CAM cannot "
                    "differentiate the logit with respect to it"
                )
            (gradients,) = torch.autograd.grad(logits[0, class_idx], activations)
        activations = activations.detach()
        weights = gradients.mean(dim=(2, 3), keepdim=True)  # GAP over gradients
        cam = F.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        return cam[0, 0].cpu().numpy()


def rescale(cam: np.ndarray) -> np.ndarray:
    """Min-max rescale a raw Grad-CAM map to [0, 1].

    A constant map (all zero included) has no range and comes back as zeros.
    """
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


# Relative range below which a positive map counts as constant. Bilinear
# upsampling of a constant map is constant only up to float32 rounding, so an
# exact comparison would miss it.
FLAT_RTOL = 1e-6


def is_flat(cam: np.ndarray) -> bool:
    """True if the raw map `cam` is constant (all zero included) within
    `FLAT_RTOL` of its maximum, so its rescaled version shows nothing."""
    top = float(cam.max())
    return top - float(cam.min()) <= FLAT_RTOL * top


def describe_map(cam: np.ndarray) -> str:
    """Title for a heatmap drawn from the raw (not rescaled) map `cam`.

    Rescaling hides two cases that would otherwise be drawn as an empty
    overlay that looks like a real map:
    - every pixel is exactly 0: after the ReLU no region raises the logit of
      the class, so Grad-CAM has nothing to show;
    - the map is positive but constant: it does not single out any region.
    """
    if float(cam.max()) == 0.0:
        return "Grad-CAM: all zero (no region supports pneumonia)"
    if is_flat(cam):
        return "Grad-CAM: constant (no region singled out)"
    return "Grad-CAM (pneumonia), scaled to its maximum"


def positive_int(text: str) -> int:
    """argparse type for `--n`: an integer of at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main(argv=None) -> list:
    """Draw Grad-CAM heatmaps for the first `n` images of a folder.

    `argv` is the list of command-line arguments; `None` means `sys.argv[1:]`.
    Returns one `(path, P(pneumonia))` pair per image drawn, in the order of
    the columns of the saved figure. Raises `FileNotFoundError` if `--images`
    is not a folder or holds no `*.jpeg` file, and `--n` below 1 is an
    argument error; nothing is written in either case.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--images", required=True,
                   help="Folder of X-ray images; its *.jpeg files are read")
    p.add_argument("--n", type=positive_int, default=4,
                   help="Number of images to draw, taken from the start of the sorted "
                        "file list (default 4; every file if the folder has fewer)")
    p.add_argument("--out", default="figures")
    args = p.parse_args(argv)

    # Check the input before loading the model: Path.glob on a folder that does
    # not exist yields nothing without an error, and matplotlib cannot lay out a
    # figure with zero columns, so both cases used to fail with an unrelated
    # message after the checkpoint had been loaded.
    folder = Path(args.images)
    if not folder.is_dir():
        raise FileNotFoundError(f"image folder not found: {folder}")
    paths = sorted(folder.glob("*.jpeg"))[: args.n]
    if not paths:
        raise FileNotFoundError(f"no *.jpeg file in {folder}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_checkpoint(args.checkpoint, device)
    cam = GradCAM(model, model.features.denseblock4)

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    # parents=True: --out may be a nested folder such as figures/run1.
    Path(args.out).mkdir(parents=True, exist_ok=True)
    # squeeze=False keeps `axes` two-dimensional (2 rows x len(paths) columns)
    # for a single image too; by default plt.subplots(2, 1) returns a
    # one-dimensional array and axes[0, i] below fails.
    fig, axes = plt.subplots(2, len(paths), figsize=(4 * len(paths), 8), squeeze=False)

    drawn = []
    for i, path in enumerate(paths):
        img = Image.open(path).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        with torch.no_grad():
            prob = torch.softmax(model(x), 1)[0, 1].item()
        raw = cam.raw(x)
        note = describe_map(raw)
        drawn.append((path, prob))
        if is_flat(raw):
            print(f"{path.name}: {note}")

        axes[0, i].imshow(img.resize((224, 224)), cmap="gray")
        axes[0, i].set_title(f"P(pneumonia) = {prob:.2f}")
        axes[1, i].imshow(img.resize((224, 224)))
        axes[1, i].imshow(rescale(raw), cmap="jet", alpha=0.4, vmin=0.0, vmax=1.0)
        axes[1, i].set_title(note, fontsize=9)
        for ax in (axes[0, i], axes[1, i]):
            ax.axis("off")

    plt.tight_layout()
    out = Path(args.out) / "gradcam.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return drawn


if __name__ == "__main__":
    main()
