"""Tests for rebuilding a model from a saved checkpoint (`src.train.load_checkpoint`).

No dataset or weight download is needed: a randomly initialised DenseNet-121 is
saved to a temporary file the way `src.train` saves `best.pt`, and loaded back.
`src.evaluate` and `src.gradcam` both load their checkpoint through this
function, so these tests also show that they need no ImageNet download.
"""

import pytest
import torch

from src import train
from src.train import build_model, load_checkpoint


def save_random_model(tmp_path, num_classes=2):
    """A randomly initialised network and the path of its saved state dict."""
    torch.manual_seed(0)
    model = build_model(num_classes=num_classes, pretrained=False)
    path = tmp_path / "best.pt"
    torch.save(model.state_dict(), path)   # the same call as src/train.py
    return model, path


def test_loaded_model_has_exactly_the_saved_parameters_and_buffers(tmp_path):
    saved, path = save_random_model(tmp_path)
    loaded = load_checkpoint(path, "cpu")

    saved_state, loaded_state = saved.state_dict(), loaded.state_dict()
    assert loaded_state.keys() == saved_state.keys()
    for name in saved_state:
        assert torch.equal(loaded_state[name], saved_state[name]), name


def test_loaded_model_is_in_eval_mode_and_reproduces_the_saved_outputs(tmp_path):
    saved, path = save_random_model(tmp_path)
    loaded = load_checkpoint(path, "cpu")
    assert not loaded.training

    saved.eval()
    torch.manual_seed(1)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(loaded(x), saved(x))


def test_no_imagenet_weights_are_requested(tmp_path, monkeypatch):
    # build_model(pretrained=True) asks torchvision for the ImageNet weights,
    # which it downloads on first use. Loading a checkpoint must build the
    # network with weights=None, exactly once. The wrapper fails before calling
    # torchvision whenever weights are requested, so a regression here never
    # triggers a download in the tests.
    _, path = save_random_model(tmp_path)
    requested = []
    original = train.models.densenet121

    def recording_densenet121(*args, **kwargs):
        weights = kwargs.get("weights")
        requested.append(weights)
        if weights is not None:
            pytest.fail(f"load_checkpoint requested the ImageNet weights: {weights}")
        return original(*args, **kwargs)

    monkeypatch.setattr(train.models, "densenet121", recording_densenet121)
    load_checkpoint(path, "cpu")
    assert requested == [None]


def test_checkpoint_with_a_different_head_is_refused(tmp_path):
    # A three-class checkpoint does not fit the two-class network and must
    # raise, not be loaded in part.
    _, path = save_random_model(tmp_path, num_classes=3)
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_checkpoint(path, "cpu")


def test_checkpoint_with_a_missing_weight_is_refused(tmp_path):
    # Loading is strict: if one entry is missing, no weight may silently keep
    # its random initial value, so the load must raise.
    torch.manual_seed(0)
    state = build_model(pretrained=False).state_dict()
    del state["classifier.bias"]
    path = tmp_path / "incomplete.pt"
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_checkpoint(path, "cpu")
