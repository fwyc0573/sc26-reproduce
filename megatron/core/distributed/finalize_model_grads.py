# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

from contextlib import nullcontext
from typing import List

import torch
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from .. import parallel_state
from ..tensor_parallel.mappings import _get_tensor_parallel_world_size_and_rank, _reduce
from ..transformer.transformer_config import TransformerConfig
from ..transformer.moe.moe_utils import get_updated_expert_bias
from ..utils import get_attr_wrapped_model, get_model_config

import torch.cuda.nvtx as nvtx
# from megatron.training import get_args
from megatron.profiler.cmd import CMD


def _allreduce_word_embedding_grads(model: List[torch.nn.Module], config: TransformerConfig):
    """
    All-reduce word embedding grads.

    Reduce grads across first and last stages to ensure that word_embeddings parameters stay in
    sync. This should only run for models that support pipelined model parallelism (BERT and GPT).
    """

    if (
        parallel_state.is_rank_in_embedding_group(ignore_virtual=True)
        and parallel_state.get_pipeline_model_parallel_world_size() > 1
    ):
        if parallel_state.is_pipeline_first_stage(ignore_virtual=True):
            model_module = model[0]
        elif parallel_state.is_pipeline_last_stage(ignore_virtual=True):
            model_module = model[-1]
        else:  # We do not support the interleaved schedule for T5 yet.
            model_module = model[0]

        # Look for module with 'pre_process' attribute to get around the fact that DDP and
        # other wrapper classes inherit from non-core MegatronModule that has
        # 'share_embeddings_and_output_weights' and 'shared_embedding_or_output_weight'
        # attributes already, causing get_attr_wrapped_model() to not unwrap anything here.
        # TODO: Clean this up once the wrapper classes inherit from core MegatronModule.
        model_module = get_attr_wrapped_model(model_module, 'pre_process', return_model_obj=True)
        if model_module.share_embeddings_and_output_weights:
            weight = model_module.shared_embedding_or_output_weight()
            grad = weight.main_grad
            # print(f"_allreduce_word_embedding_grads | grad.shape: {grad.shape}, grad.d: {grad.dtype}")
            torch.distributed.all_reduce(grad, group=parallel_state.get_embedding_group())
            cmd = CMD.get_current_cmd()
            if cmd is not None:
                cmd.set_tensor_shape_and_dtype(grad.shape, grad.dtype)


def _allreduce_position_embedding_grads(model: List[torch.nn.Module], config: TransformerConfig):
    """
    All-reduce position_embeddings grad across first (encoder) and split (decoder) stages to
    ensure that position embeddings parameters stay in sync. This should only run for T5 models
    with pipeline parallelism.
    """
    if (
        parallel_state.is_rank_in_position_embedding_group()
        and parallel_state.get_pipeline_model_parallel_world_size() > 1
        and config.pipeline_model_parallel_split_rank is not None
    ):
        model_module = model[0]
        grad = get_attr_wrapped_model(
            model_module, 'language_model.embedding.position_embeddings.weight.main_grad'
        )
        torch.distributed.all_reduce(grad, group=parallel_state.get_position_embedding_group())
        cmd = CMD.get_current_cmd()
        if cmd is not None:
            cmd.set_tensor_shape_and_dtype(grad.shape, grad.dtype)

def _allreduce_embedding_grads(model: List[torch.nn.Module], config: TransformerConfig):
    """
    All-reduce both word and position embeddings.
    """
    _allreduce_word_embedding_grads(model, config)
    _allreduce_position_embedding_grads(model, config) # for T5


def _allreduce_layernorm_grads(model: List[torch.nn.Module], config: TransformerConfig, args=None):
    """
    All-reduce layernorm grads (for sequence parallelism).
    """

    # All-reduce layernorm parameters across model parallel nodes
    # when sequence parallelism is used
    if _get_tensor_parallel_world_size_and_rank()[0] > 1 and (
        config.sequence_parallel or config.qk_layernorm
    ):
        grads = []
        for model_chunk in model:
            for name, param in get_attr_wrapped_model(model_chunk, 'named_parameters')():
                if (
                    getattr(param, 'sequence_parallel', False)
                    or 'q_layernorm' in name
                    or 'k_layernorm' in name
                ):
                    grad = param.main_grad
                    grads.append(grad.data)
        if grads:
            cmd = None
            if (args is not None and getattr(args, "simu_rank", None) is not None
                    and getattr(args, "stage_operations_trace", None) is not None
                    and getattr(args, "simu_micro_batch_ids", None) is not None):
                cmd = CMD(
                    rank_id=(args.fake_current_rank_id if args.is_scaling_mode else args.simu_rank),
                    mg_state="finalize", name_cmd="tp_allreduce",
                    use_cuda=True, stage_operations_trace_dict=args.stage_operations_trace,
                    micro_batch_ids_dict=args.simu_micro_batch_ids,
                    stage_id=(args.pp_rank if args.is_scaling_mode else args.simu_stage_id),
                    simu_start=args.simu_start, trace_start=args.trace_start,
                    current_iter=args.current_iter, args=args,
                    description="Synchronize sequence-parallel and QK layernorm gradients",
                )
                CMD.set_current_cmd(cmd)
            with (cmd if cmd is not None else nullcontext()), (
                cmd.phase_range("compute") if cmd is not None else nullcontext()
            ):
                coalesced = _flatten_dense_tensors(grads)
                if cmd is not None:
                    cmd.set_tensor_shape_and_dtype(coalesced.shape, coalesced.dtype)
                _reduce(coalesced, func="_allreduce_layernorm_grads")
                for buf, synced in zip(grads, _unflatten_dense_tensors(coalesced, grads)):
                    buf.copy_(synced)


def _update_router_expert_bias(model: List[torch.nn.Module], config: TransformerConfig):
    """Update router expert_bias after a global-batch step."""
    tokens_per_expert_list = []
    expert_bias_list = []
    for model_chunk in model:
        for module in get_attr_wrapped_model(model_chunk, 'modules')():
            if hasattr(module, 'expert_bias') and hasattr(module, 'local_tokens_per_expert') and module.training:
                if module.expert_bias is None or module.local_tokens_per_expert is None:
                    continue
                tokens_per_expert_list.append(module.local_tokens_per_expert)
                expert_bias_list.append(module.expert_bias)

    if len(expert_bias_list) == 0:
        return

    stacked_tokens_per_expert = torch.stack(tokens_per_expert_list, dim=0)
    stacked_expert_bias = torch.stack(expert_bias_list, dim=0)
    stacked_updated_expert_bias = get_updated_expert_bias(
        stacked_tokens_per_expert,
        stacked_expert_bias,
        config.moe_router_bias_update_rate,
        is_scaling_mode=config.is_scaling_mode,
    )
    for expert_bias, updated_expert_bias, tokens_per_expert in zip(
        expert_bias_list, stacked_updated_expert_bias, tokens_per_expert_list
    ):
        expert_bias.copy_(updated_expert_bias)
        tokens_per_expert.zero_()


def finalize_model_grads(model: List[torch.nn.Module], args):
    """
    All-reduce all model grads across DP replicas, layernorm grads for sequence parallelism,
    embedding grads across first and last pipeline stages (if not tied).
    """

    config = get_model_config(model[0])
    can_trace_cmd = (
        args is not None
        and getattr(args, "simu_rank", None) is not None
        and getattr(args, "stage_operations_trace", None) is not None
        and getattr(args, "simu_micro_batch_ids", None) is not None
    )

    # All-reduce / reduce-scatter across DP replicas.
    if config.timers is not None:
        config.timers('all-grads-sync', log_level=1).start(barrier=config.barrier_with_L1_time)
    if can_trace_cmd:
        cmd = CMD(
            rank_id=args.simu_rank,
            mg_state=args.simu_state,
            name_cmd="dp_allreduce",
            use_cuda=True,
            stage_operations_trace_dict=args.stage_operations_trace,
            micro_batch_ids_dict=args.simu_micro_batch_ids,
            stage_id=args.simu_stage_id,
            simu_start=args.simu_start,
            description="model_chunk.finish_grad_sync(), All-reduce / reduce-scatter across DP replicas",
            group_kind="dp",
            trace_start=args.trace_start,
            current_iter=args.current_iter,
            args=args,
            op_semantics=(
                "wait_flush_only" if getattr(args, "overlap_grad_reduce", False) else "full_sync"
            ),
        )
        CMD.set_current_cmd(cmd)
        with cmd:
            nvtx.range_push(f"allreduce_grads_sync_model_chunk")
            # YC: check here, does it include ep optimizer's allreduce?
            for model_chunk in model:
                model_chunk.finish_grad_sync()
            nvtx.range_pop()
    else:
        nvtx.range_push(f"allreduce_grads_sync_model_chunk")
        for model_chunk in model:
            model_chunk.finish_grad_sync()
        nvtx.range_pop()

    if config.timers is not None:
        config.timers('all-grads-sync').stop()

    # All-reduce layer-norm grads (for sequence parallelism).
    if config.timers is not None:
        config.timers('layernorm-grads-all-reduce', log_level=1).start(
            barrier=config.barrier_with_L1_time
        )
    # sequence_parallel
    _allreduce_layernorm_grads(model, config, args)
    if config.timers is not None:
        config.timers('layernorm-grads-all-reduce').stop()

    # All-reduce embedding grads (for pipeline parallelism).
    if config.timers is not None:
        config.timers('embedding-grads-all-reduce', log_level=1).start(
            barrier=config.barrier_with_L1_time
        )
    # 拆分了_allreduce_embedding_grads()函数分别对应到了_allreduce_word_embedding_grads()和_allreduce_position_embedding_grads()
    if (
        parallel_state.is_rank_in_embedding_group(ignore_virtual=True)
        and parallel_state.get_pipeline_model_parallel_world_size() > 1
    ):
        if can_trace_cmd:
            cmd = CMD(
                rank_id=args.simu_rank,
                mg_state=args.simu_state,
                name_cmd="ep_allreduce",
                use_cuda=True,
                stage_operations_trace_dict=args.stage_operations_trace,
                micro_batch_ids_dict=args.simu_micro_batch_ids,
                stage_id=args.simu_stage_id,
                simu_start=args.simu_start,
                description="_allreduce_word_embedding_grads",
                group_kind="ep",
                trace_start=args.trace_start,
                current_iter=args.current_iter,
                args=args
            )
            CMD.set_current_cmd(cmd)
            with cmd:
                nvtx.range_push(f"allreduce_word_embedding_grads")
                _allreduce_word_embedding_grads(model, config)
                nvtx.range_pop()
        else:
            nvtx.range_push(f"allreduce_word_embedding_grads")
            _allreduce_word_embedding_grads(model, config)
            nvtx.range_pop()

    if (
        parallel_state.is_rank_in_position_embedding_group()
        and parallel_state.get_pipeline_model_parallel_world_size() > 1
        and config.pipeline_model_parallel_split_rank is not None
    ):
        if can_trace_cmd:
            cmd = CMD(
                rank_id=args.simu_rank,
                mg_state=args.simu_state,
                name_cmd="pep_allreduce",
                use_cuda=True,
                stage_operations_trace_dict=args.stage_operations_trace,
                micro_batch_ids_dict=args.simu_micro_batch_ids,
                stage_id=args.simu_stage_id,
                simu_start=args.simu_start,
                description="_allreduce_position_embedding_grads",
                group_kind="pep",
                trace_start=args.trace_start,
                current_iter=args.current_iter,
                args=args
            )
            with cmd:
                nvtx.range_push(f"allreduce_position_embedding_grads")
                _allreduce_position_embedding_grads(model, config)
                nvtx.range_pop()
        else:
            nvtx.range_push(f"allreduce_position_embedding_grads")
            _allreduce_position_embedding_grads(model, config)
            nvtx.range_pop()

    if config.timers is not None:
        config.timers('embedding-grads-all-reduce').stop()

    if config.moe_router_enable_expert_bias:
        _update_router_expert_bias(model, config)
