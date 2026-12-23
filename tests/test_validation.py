"""Known-value tests for the validation scores that choose the saved checkpoint.

The "model" is nn.Identity and each input row already holds two logits, so
P(pneumonia) = softmax(row)[1] is set exactly by the test. No image, no network.
"""
import math

import pytest
import torch
import torch.nn as nn

from src import train
from src.train import validation_scores


def loader(p_pneumonia, labels, batch_size=2):
    """Batches of (logits, label) with softmax(logits)[1] equal to p_pneumonia."""
    logits = torch.tensor([[0.0, math.log(p / (1 - p))] for p in p_pneumonia])
    y = torch.tensor(labels)
    return [(logits[i:i + batch_size], y[i:i + batch_size])
            for i in range(0, len(labels), batch_size)]


LABELS = [0, 0, 1, 1]


def test_auroc_and_accuracy_match_hand_computed_values():
    # Pairs (normal, pneumonia): 0.1<0.4, 0.1<0.9, 0.6>0.4, 0.6<0.9 -> AUROC 3/4.
    # Argmax predictions 0, 1, 0, 1 -> 2 of 4 correct.
    scores = validation_scores(nn.Identity(), loader([0.1, 0.6, 0.4, 0.9], LABELS), "cpu")
    assert scores["auroc"] == pytest.approx(0.75)
    assert scores["accuracy"] == pytest.approx(0.5)


def test_scores_do_not_depend_on_batch_boundaries():
    p = [0.1, 0.6, 0.4, 0.9]
    one = validation_scores(nn.Identity(), loader(p, LABELS, batch_size=1), "cpu")
    all_ = validation_scores(nn.Identity(), loader(p, LABELS, batch_size=4), "cpu")
    assert one == pytest.approx(all_)


def test_checkpoint_is_chosen_on_auroc_not_accuracy():
    # Ranks every case correctly but calls them all normal: accuracy 0.5, AUROC 1.
    ranks_well = validation_scores(nn.Identity(), loader([0.40, 0.45, 0.46, 0.49], LABELS), "cpu")
    # More correct at 0.5 but ranks one pair wrongly: accuracy 0.75, AUROC 0.75.
    thresholds_well = validation_scores(nn.Identity(), loader([0.1, 0.2, 0.9, 0.15], LABELS), "cpu")
    assert ranks_well["accuracy"] < thresholds_well["accuracy"]
    assert train.CHECKPOINT_METRIC == "auroc"
    assert ranks_well[train.CHECKPOINT_METRIC] > thresholds_well[train.CHECKPOINT_METRIC]


def test_a_validation_split_with_one_class_is_refused():
    with pytest.raises(ValueError, match="both classes"):
        validation_scores(nn.Identity(), loader([0.2, 0.7], [1, 1]), "cpu")
