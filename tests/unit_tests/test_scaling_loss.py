"""Exercise fake forward/backward loss normalization at the model call seam."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.profiler import utils


@pytest.mark.parametrize("microbatches", [4, 8])
@pytest.mark.parametrize("loss_scale", [1.0, 16.0])
def test_fake_loss_uses_logical_microbatches_before_backward_scaling(microbatches, loss_scale):
    weight = torch.nn.Parameter(torch.tensor(2.0))

    class GPT:
        def __call__(self, *args, **kwargs):
            return weight * torch.ones(1, 4)

    model = GPT()
    args = SimpleNamespace(is_pre_process=True, is_post_process=True, simu_state="steady",
        stage_operations_trace={}, simu_micro_batch_ids={}, pp_rank=0, simu_start=False,
        trace_start=0, current_iter=0, context_parallel_size=1, fake_dp=1)
    config = SimpleNamespace(timers=None, deallocate_pipeline_outputs=False,
        grad_scale_func=lambda loss: loss * loss_scale)
    batch = (None, None, torch.ones(1, 4), None, None)
    with mock.patch.object(utils, "CMD") as cmd, \
         mock.patch.object(utils, "unwrap_model", return_value=[model]), \
         mock.patch.object(utils, "sim_get_batch", return_value=batch), \
         mock.patch.object(utils, "get_num_microbatches", return_value=microbatches), \
         mock.patch("megatron.core.models.gpt.GPTModel", GPT):
        cmd.return_value.__enter__.return_value = cmd.return_value
        cmd.return_value.phase_range.side_effect = lambda phase: nullcontext()
        output, input_tensor = utils.sim_forward_step(0, [model], None, args, None, config, None)
        assert output.item() == pytest.approx(2.0 / microbatches)
        utils.sim_backward_step(0, input_tensor, [output], [None], None, config)
    assert weight.grad.item() == pytest.approx(loss_scale / microbatches)
