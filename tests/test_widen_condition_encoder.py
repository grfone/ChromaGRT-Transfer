"""Tests for widening a checkpoint to a larger condition vocabulary.

A transfer run on a dataset whose condition vocabulary is the union of its own
and the checkpoint's needs the encoder's first layer widened. The contract:
the pretrained columns are kept, in place, with their values; the columns the
checkpoint never saw keep the model's own initialisation; a checkpoint that is
wider than the model is refused rather than truncated.
"""

from __future__ import annotations

import pytest
import torch

from src.training.model_backends.chromagrt_pretrained import widen_condition_encoder

KEY = "condition_encoder.0.weight"
HIDDEN = 4


def _checkpoint(width: int, value: float) -> dict:
    return {KEY: torch.full((HIDDEN, width), value)}


def _model_state(width: int, value: float) -> dict:
    return {KEY: torch.full((HIDDEN, width), value)}


def test_same_width_is_returned_unchanged():
    checkpoint = _checkpoint(6, 1.0)
    assert widen_condition_encoder(checkpoint, _model_state(6, 0.0)) is checkpoint


def test_narrow_checkpoint_is_widened_and_pretrained_values_are_kept():
    widened = widen_condition_encoder(_checkpoint(6, 1.0), _model_state(10, 0.5))
    assert widened[KEY].shape == (HIDDEN, 10)
    # the six columns the checkpoint knows keep its values
    assert torch.equal(widened[KEY][:, :6], torch.full((HIDDEN, 6), 1.0))
    # the four it never saw keep the model's own initialisation
    assert torch.equal(widened[KEY][:, 6:], torch.full((HIDDEN, 4), 0.5))


def test_widening_does_not_mutate_the_model_state():
    model_state = _model_state(10, 0.5)
    widen_condition_encoder(_checkpoint(6, 1.0), model_state)
    assert torch.equal(model_state[KEY], torch.full((HIDDEN, 10), 0.5))


def test_wider_checkpoint_is_refused():
    with pytest.raises(ValueError, match="refusing to drop pretrained columns"):
        widen_condition_encoder(_checkpoint(10, 1.0), _model_state(6, 0.5))


def test_hidden_size_mismatch_is_refused():
    with pytest.raises(ValueError, match="hidden units"):
        widen_condition_encoder({KEY: torch.full((8, 6), 1.0)}, _model_state(10, 0.5))
