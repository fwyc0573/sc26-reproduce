from types import SimpleNamespace

import pytest

from megatron.core.distributed.distributed_data_parallel import _resolve_bucketing_pipeline_rank


def test_resolve_bucketing_pipeline_rank_uses_parallel_state_outside_scaling() -> None:
    args = SimpleNamespace(is_scaling_mode=False, pp_rank=7)
    assert _resolve_bucketing_pipeline_rank(args, default_pipeline_rank=1) == 1


def test_resolve_bucketing_pipeline_rank_uses_fake_pp_rank_in_scaling_mode() -> None:
    args = SimpleNamespace(is_scaling_mode=True, pp_rank=3)
    assert _resolve_bucketing_pipeline_rank(args, default_pipeline_rank=0) == 3


def test_resolve_bucketing_pipeline_rank_fails_fast_without_fake_pp_rank() -> None:
    args = SimpleNamespace(is_scaling_mode=True, pp_rank=None)
    with pytest.raises(RuntimeError, match='pp_rank'):
        _resolve_bucketing_pipeline_rank(args, default_pipeline_rank=0)


@pytest.mark.parametrize("scaling,physical_dp,logical_dp,expected", [
    (False, 2, 8, 0.5), (True, 1, 2, 0.5), (True, 1, 4, 0.25),
])
def test_ddp_gradient_scaling_uses_logical_dp_without_changing_physical_groups(
    scaling, physical_dp, logical_dp, expected
):
    import torch
    from unittest import mock
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
    from megatron.core.transformer.transformer_config import TransformerConfig

    module = torch.nn.Module()
    module.register_parameter("dense", torch.nn.Parameter(torch.ones(2)))
    module.register_parameter("expert", torch.nn.Parameter(torch.ones(2)))
    module.expert.allreduce = False
    args = SimpleNamespace(is_scaling_mode=scaling, fake_dp=logical_dp, pp_rank=0,
                           scaling_disable_ddp_wrap=False)
    dense_group, expert_group = object(), object()
    with mock.patch("megatron.training.get_args", return_value=args), mock.patch(
        "megatron.core.distributed.distributed_data_parallel.ParamAndGradBuffer"
    ) as buffer, mock.patch.object(torch.distributed, "get_world_size", return_value=physical_dp), \
        mock.patch.object(torch.distributed, "is_initialized", return_value=False), \
        mock.patch("megatron.core.parallel_state.get_pipeline_model_parallel_rank", return_value=0):
        DistributedDataParallel(TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=1),
                                DistributedDataParallelConfig(overlap_grad_reduce=False),
                                module, dense_group, expert_group)
    assert len(buffer.call_args_list) == 2
    assert [call.args[4] for call in buffer.call_args_list] == [dense_group, expert_group]
    assert all(call.args[7] == expected for call in buffer.call_args_list)
