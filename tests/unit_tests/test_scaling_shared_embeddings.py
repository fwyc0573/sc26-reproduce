"""Verify fake shared weights and optimizer main parameters initialize together."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.training import training


def model(weight, first, last, shared=True):
    return SimpleNamespace(pre_process=first, post_process=last,
        share_embeddings_and_output_weights=shared,
        shared_embedding_or_output_weight=lambda: weight)


def test_last_stage_replays_the_initial_first_stage_weight(tmp_path):
    initial = torch.nn.Parameter(torch.arange(12.0).reshape(4, 3))
    first = model(initial, True, False)
    last_weight = torch.nn.Parameter(torch.zeros_like(initial))
    last = model(last_weight, False, True)
    optimizer = SimpleNamespace(reload_model_params=mock.Mock())
    with mock.patch.object(training, "unwrap_model", side_effect=lambda chunks: chunks):
        training._initialize_scaling_shared_embeddings([first], optimizer, 0, str(tmp_path))
        initial.data.add_(10.0)
        training._initialize_scaling_shared_embeddings([last], optimizer, 0, str(tmp_path))
    torch.testing.assert_close(last_weight, torch.arange(12.0).reshape(4, 3))
    optimizer.reload_model_params.assert_called_once_with()


def test_missing_first_stage_weight_cannot_initialize_last_stage(tmp_path):
    last = model(torch.nn.Parameter(torch.zeros(4, 3)), False, True)
    optimizer = SimpleNamespace(reload_model_params=mock.Mock())
    with mock.patch.object(training, "unwrap_model", side_effect=lambda chunks: chunks):
        with pytest.raises(FileNotFoundError, match="shared_embedding_from_rank0"):
            training._initialize_scaling_shared_embeddings([last], optimizer, 0, str(tmp_path))
    optimizer.reload_model_params.assert_not_called()


@pytest.mark.parametrize("first,last,shared", [(True, True, True), (False, False, True),
                                              (False, True, False)])
def test_stages_without_a_remote_shared_weight_do_not_replay(tmp_path, first, last, shared):
    chunk = model(torch.nn.Parameter(torch.ones(4, 3)), first, last, shared)
    optimizer = SimpleNamespace(reload_model_params=mock.Mock())
    with mock.patch.object(training, "unwrap_model", side_effect=lambda chunks: chunks):
        training._initialize_scaling_shared_embeddings([chunk], optimizer, 0, str(tmp_path))
    assert not list(tmp_path.iterdir())
    optimizer.reload_model_params.assert_not_called()
