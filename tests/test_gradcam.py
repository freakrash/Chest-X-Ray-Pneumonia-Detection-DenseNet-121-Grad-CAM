"""Tests for the Grad-CAM implementation.

No dataset, checkpoint or weight download is needed: the known-value tests use
a two-channel toy network whose Grad-CAM map can be worked out by hand, and the
DenseNet tests use a randomly initialised network on a random image. They check
the computation, not where a trained model looks.
"""

import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.gradcam import GradCAM, describe_map, is_flat, rescale
from src.train import build_model

TOL = 1e-6


class ToyNet(nn.Module):
    """Identity 1x1 convolution (the Grad-CAM target layer), global average
    pooling, then a fixed linear head.

    With activations A_k (k = channel) of size H x W and head weights w[c, k]:
        logit_c            = sum_k w[c, k] * mean(A_k)
        d logit_c / d A_k  = w[c, k] / (H * W)   at every pixel
    so the Grad-CAM channel weight is w[c, k] / (H * W) and the map is
        relu(sum_k w[c, k] * A_k) / (H * W),
    which Grad-CAM then rescales to [0, 1].
    """

    def __init__(self, head):
        super().__init__()
        self.layer = nn.Conv2d(2, 2, kernel_size=1, bias=False)
        self.head = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.layer.weight.copy_(torch.eye(2).reshape(2, 2, 1, 1))
            self.head.weight.copy_(torch.tensor(head, dtype=torch.float32))

    def forward(self, x):
        return self.head(self.layer(x).mean(dim=(2, 3)))


def ramp_input():
    """Channel 0 rises 0, 1, 2, 3 from left to right; channel 1 is all 1."""
    x = torch.zeros(1, 2, 4, 4)
    x[0, 0] = torch.arange(4.0).repeat(4, 1)
    x[0, 1] = 1.0
    return x


def test_toy_network_gives_the_hand_computed_map():
    # Class 1 has weights (+1, -1): map = relu(A_0 - A_1) = relu(column - 1),
    # i.e. 0, 0, 1, 2 across the columns, rescaled by its maximum to 0, 0, 0.5, 1.
    model = ToyNet(head=[[0.0, 0.0], [1.0, -1.0]])
    heat = GradCAM(model, model.layer)(ramp_input(), class_idx=1)

    expected = np.tile([0.0, 0.0, 0.5, 1.0], (4, 1))
    np.testing.assert_allclose(heat, expected, atol=TOL)


def test_toy_network_map_follows_the_requested_class():
    # Class 0 has weights (-1, +3): map = relu(3 - column) = 3, 2, 1, 0,
    # rescaled to 1, 2/3, 1/3, 0. It is the mirror image of the class-1 trend.
    model = ToyNet(head=[[-1.0, 3.0], [1.0, -1.0]])
    cam = GradCAM(model, model.layer)

    heat0 = cam(ramp_input(), class_idx=0)
    np.testing.assert_allclose(heat0, np.tile([1.0, 2 / 3, 1 / 3, 0.0], (4, 1)), atol=TOL)
    heat1 = cam(ramp_input(), class_idx=1)
    np.testing.assert_allclose(heat1, np.tile([0.0, 0.0, 0.5, 1.0], (4, 1)), atol=TOL)


def test_map_is_all_zero_when_no_region_supports_the_class():
    # Class 1 with weights (-1, -1): the weighted sum is negative everywhere,
    # the ReLU removes it, and the map is 0 everywhere (finite, not NaN).
    model = ToyNet(head=[[0.0, 0.0], [-1.0, -1.0]])
    heat = GradCAM(model, model.layer)(ramp_input(), class_idx=1)

    assert np.isfinite(heat).all()
    np.testing.assert_array_equal(heat, np.zeros((4, 4), dtype=np.float32))


def test_raw_map_keeps_the_hand_computed_scale():
    # Before rescaling, the class-1 map is relu(column - 1) / (H * W) with
    # H * W = 16: 0, 0, 1/16, 2/16 across the columns.
    model = ToyNet(head=[[0.0, 0.0], [1.0, -1.0]])
    cam = GradCAM(model, model.layer)
    raw = cam.raw(ramp_input(), class_idx=1)

    np.testing.assert_allclose(raw, np.tile([0.0, 0.0, 1 / 16, 2 / 16], (4, 1)), atol=TOL)
    np.testing.assert_allclose(cam(ramp_input(), class_idx=1), rescale(raw), atol=TOL)


# --- telling an empty or constant map apart from a real one -------------------

def test_all_zero_map_is_described_as_such():
    # Same network as the all-zero test above: the rescaled map cannot be told
    # apart from a map whose minimum is everywhere, but the raw map can.
    model = ToyNet(head=[[0.0, 0.0], [-1.0, -1.0]])
    raw = GradCAM(model, model.layer).raw(ramp_input(), class_idx=1)

    np.testing.assert_array_equal(raw, np.zeros((4, 4), dtype=np.float32))
    assert is_flat(raw)
    assert describe_map(raw) == "Grad-CAM: all zero (no region supports pneumonia)"


def test_constant_positive_map_is_described_as_constant():
    # Class 1 with weights (0, +1): map = relu(A_1) / 16 = 1/16 everywhere.
    # It is positive, so not "all zero", but it singles out no region, and
    # rescaling turns it into zeros as well.
    model = ToyNet(head=[[0.0, 0.0], [0.0, 1.0]])
    raw = GradCAM(model, model.layer).raw(ramp_input(), class_idx=1)

    np.testing.assert_allclose(raw, np.full((4, 4), 1 / 16), atol=TOL)
    np.testing.assert_array_equal(rescale(raw), np.zeros((4, 4), dtype=np.float32))
    assert is_flat(raw)
    assert describe_map(raw) == "Grad-CAM: constant (no region singled out)"


def test_varying_map_is_described_as_a_real_map():
    model = ToyNet(head=[[0.0, 0.0], [1.0, -1.0]])
    raw = GradCAM(model, model.layer).raw(ramp_input(), class_idx=1)

    assert not is_flat(raw)
    assert describe_map(raw) == "Grad-CAM (pneumonia), scaled to its maximum"


def test_flat_check_tolerates_float_rounding_only():
    # A constant map that picked up float32 rounding still counts as flat; a
    # map whose range is one part in a thousand of its maximum does not.
    base = np.full((8, 8), 0.25, dtype=np.float32)
    rounded = base.copy()
    rounded[0, 0] = np.nextafter(np.float32(0.25), np.float32(1.0))
    assert is_flat(rounded)

    varied = base.copy()
    varied[0, 0] = 0.25 * (1 + 1e-3)
    assert not is_flat(varied)
    assert describe_map(varied) == "Grad-CAM (pneumonia), scaled to its maximum"


def test_map_is_upsampled_to_the_input_size():
    # A stride-2 target layer halves the resolution; the map must come back
    # at the input resolution.
    model = nn.Sequential(nn.Conv2d(3, 4, kernel_size=3, stride=2, padding=1),
                          nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))
    torch.manual_seed(0)
    heat = GradCAM(model, model[0])(torch.randn(1, 3, 16, 24), class_idx=1)
    assert heat.shape == (16, 24)


# --- the gradient is taken without a module backward hook ------------------

def test_no_warning_when_the_target_layer_input_needs_no_gradient():
    # The image itself needs no gradient. A full backward hook on the first
    # layer would then warn that it "is firing when gradients are computed
    # with respect to module outputs since no inputs require gradients".
    # Here any warning is turned into an error, and the map must still be
    # the hand-computed one.
    model = ToyNet(head=[[0.0, 0.0], [1.0, -1.0]])
    assert not ramp_input().requires_grad
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        heat = GradCAM(model, model.layer)(ramp_input(), class_idx=1)
    np.testing.assert_allclose(heat, np.tile([0.0, 0.0, 0.5, 1.0], (4, 1)), atol=TOL)


def test_parameter_gradients_are_left_untouched():
    # The class logit is differentiated with respect to the activations only;
    # nothing is accumulated into the parameters' .grad.
    model = ToyNet(head=[[0.0, 0.0], [1.0, -1.0]])
    GradCAM(model, model.layer)(ramp_input(), class_idx=1)
    assert all(p.grad is None for p in model.parameters())


def test_map_can_be_computed_inside_a_no_grad_block():
    model = ToyNet(head=[[0.0, 0.0], [1.0, -1.0]])
    cam = GradCAM(model, model.layer)
    with torch.no_grad():
        heat = cam(ramp_input(), class_idx=1)
    np.testing.assert_allclose(heat, np.tile([0.0, 0.0, 0.5, 1.0], (4, 1)), atol=TOL)


def test_frozen_target_layer_is_refused_with_a_clear_error():
    # With every parameter frozen and an input that needs no gradient there is
    # nothing to differentiate; this must raise, not return a map of zeros.
    model = ToyNet(head=[[0.0, 0.0], [1.0, -1.0]])
    for p in model.parameters():
        p.requires_grad_(False)
    with pytest.raises(RuntimeError, match="does not require a gradient"):
        GradCAM(model, model.layer)(ramp_input(), class_idx=1)


# --- DenseNet-121, as used by src/gradcam.py ---------------------------------

SIZE = 64  # smallest convenient input; the last dense block then outputs 2x2


@pytest.fixture(scope="module")
def densenet_maps():
    """Grad-CAM maps for both classes on one random image."""
    torch.manual_seed(0)
    model = build_model(pretrained=False)   # random weights, no download
    model.eval()
    cam = GradCAM(model, model.features.denseblock4)   # same layer as src/gradcam.py
    x = torch.randn(1, 3, SIZE, SIZE)
    return [cam(x, class_idx=c) for c in (0, 1)]


def test_densenet_map_has_the_input_size(densenet_maps):
    for heat in densenet_maps:
        assert isinstance(heat, np.ndarray)
        assert heat.shape == (SIZE, SIZE)


def test_densenet_map_lies_in_zero_one(densenet_maps):
    for heat in densenet_maps:
        assert np.isfinite(heat).all()
        assert heat.min() >= 0.0
        assert heat.max() <= 1.0


def test_densenet_map_is_not_constant(densenet_maps):
    # A class with no supporting region gives an all-zero map (see the toy test
    # above), which can happen for one class of an untrained network. At least
    # one of the two classes must give a map that varies and spans [0, 1].
    varying = [h for h in densenet_maps if h.max() - h.min() > 0.5]
    assert varying, "Grad-CAM map is constant for both classes"
    for heat in varying:
        assert heat.min() == pytest.approx(0.0, abs=1e-6)
        assert heat.max() == pytest.approx(1.0, abs=1e-5)


def test_densenet_map_is_reproducible():
    torch.manual_seed(0)
    model = build_model(pretrained=False)
    model.eval()
    cam = GradCAM(model, model.features.denseblock4)
    x = torch.randn(1, 3, SIZE, SIZE)
    np.testing.assert_array_equal(cam(x, class_idx=1), cam(x, class_idx=1))
