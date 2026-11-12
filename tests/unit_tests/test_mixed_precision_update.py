"""Regression coverage for scaled and nonfinite mixed-precision updates."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.optimizer.optimizer import MixedPrecisionOptimizer


@pytest.mark.parametrize("values, expected_success", [([8.0, -4.0], True),
    ([float("nan"), 4.0], False), ([float("inf"), 4.0], False)])
def test_scaled_gradients_are_unscaled_and_nonfinite_updates_are_skipped(values, expected_success):
    grads = torch.tensor(values, device="cuda")
    scaler = SimpleNamespace(inv_scale=torch.tensor([0.25], device="cuda"), update=mock.Mock())
    inner = mock.Mock()
    copy_back = mock.Mock()
    clip = mock.Mock(side_effect=lambda maximum: float(torch.linalg.vector_norm(grads)))
    optimizer = SimpleNamespace(config=SimpleNamespace(timers=None, clip_grad=1.0,
        log_num_zeros_in_grad=False), grad_scaler=scaler, found_inf=torch.tensor([0.0], device="cuda"),
        _collect_main_grad_data_for_unscaling=lambda: [grads],
        get_model_parallel_group=lambda: None, _copy_model_grads_to_main_grads=mock.Mock(),
        _copy_main_params_to_model_params=copy_back, clip_grad_norm=clip, optimizer=inner)
    optimizer._unscale_main_grads_and_check_for_nan = lambda: (
        MixedPrecisionOptimizer._unscale_main_grads_and_check_for_nan(optimizer))
    with mock.patch.object(torch.distributed, "all_reduce"):
        successful, norm, zeros = MixedPrecisionOptimizer.step(optimizer)
    assert successful is expected_success
    scaler.update.assert_called_once_with(not expected_success)
    if expected_success:
        torch.testing.assert_close(grads, torch.tensor([2.0, -1.0], device="cuda"))
        assert norm == pytest.approx(5.0 ** 0.5)
        inner.step.assert_called_once_with()
        copy_back.assert_called_once_with()
    else:
        assert norm is None and zeros is None
        inner.step.assert_not_called()
        copy_back.assert_not_called()
        clip.assert_not_called()


def test_unscaled_bfloat_update_does_not_require_a_scaler():
    inner = mock.Mock()
    copy_back = mock.Mock()
    optimizer = SimpleNamespace(config=SimpleNamespace(timers=None, clip_grad=0.0,
        log_num_zeros_in_grad=False), grad_scaler=None, optimizer=inner,
        _copy_model_grads_to_main_grads=mock.Mock(), _copy_main_params_to_model_params=copy_back,
        _unscale_main_grads_and_check_for_nan=mock.Mock())
    assert MixedPrecisionOptimizer.step(optimizer) == (True, None, None)
    optimizer._unscale_main_grads_and_check_for_nan.assert_not_called()
    inner.step.assert_called_once_with()
    copy_back.assert_called_once_with()
