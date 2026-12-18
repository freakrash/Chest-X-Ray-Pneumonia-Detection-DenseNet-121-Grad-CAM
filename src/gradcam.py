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
        cam = cam[0, 0].cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def main(argv=None) -> list:
    """Draw Grad-CAM heatmaps for the first `n` images of a folder.

    `argv` is the list of command-line arguments; `None` means `sys.argv[1:]`.
    Returns one `(path, P(pneumonia))` pair per image drawn, in the order of
    the columns of the saved figure.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--images", required=True, help="Folder of X-ray images")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--out", default="figures")
    args = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_checkpoint(args.checkpoint, device)
    cam = GradCAM(model, model.features.denseblock4)

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    paths = sorted(Path(args.images).glob("*.jpeg"))[: args.n]
    Path(args.out).mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, len(paths), figsize=(4 * len(paths), 8))

    drawn = []
    for i, path in enumerate(paths):
        img = Image.open(path).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        with torch.no_grad():
            prob = torch.softmax(model(x), 1)[0, 1].item()
        heat = cam(x)
        drawn.append((path, prob))

        axes[0, i].imshow(img.resize((224, 224)), cmap="gray")
        axes[0, i].set_title(f"P(pneumonia) = {prob:.2f}")
        axes[1, i].imshow(img.resize((224, 224)))
        axes[1, i].imshow(heat, cmap="jet", alpha=0.4)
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
