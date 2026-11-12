# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

import contextlib
from typing import Callable, Iterator, List, Optional, Union

import torch
from torch.autograd.variable import Variable

from megatron.core import parallel_state
from megatron.core.enums import ModelType
from megatron.core.pipeline_parallel import p2p_communication
from megatron.core.transformer.moe.router import MoEAuxLossAutoScaler
from megatron.core.utils import get_attr_wrapped_model, get_model_config, get_model_type

import torch.cuda.nvtx as nvtx
from megatron.training import get_args
from megatron.profiler.cmd import CMD, current_cmd_var

# Types
Shape = Union[List[int], torch.Size]


def get_forward_backward_func():
    """Retrieves the appropriate forward_backward function given the
    configuration of parallel_state.

    Returns a function that will perform all of the forward and
    backward passes of the model given the pipeline model parallel
    world size and virtual pipeline model parallel world size in the
    global parallel_state.

    Note that if using sequence parallelism, the sequence length component of
    the tensor shape is updated to original_sequence_length /
    tensor_model_parallel_world_size.

    The function returned takes the following arguments:

    forward_step_func (required): A function that takes a data
        iterator and a model as its arguments and return the model's
        forward output and the loss function. The loss function should
        take one torch.Tensor and return a torch.Tensor of loss and a
        dictionary of string -> torch.Tensor.

        A third argument, checkpoint_activations_microbatch, indicates
        that the activations for this microbatch should be
        checkpointed. A None value for this argument indicates that
        the default from the configuration should be used. This is
        used when the
        num_microbatches_with_partial_activation_checkpoints is used.

        For example:

        def loss_func(loss_mask, output_tensor):
            losses = output_tensor.float()
            loss_mask = loss_mask.view(-1).float()
            loss = torch.sum(losses.view(-1) * loss_mask) / loss_mask.sum()

            # Reduce loss for logging.
            averaged_loss = average_losses_across_data_parallel_group([loss])

            return loss, {'lm loss': averaged_loss[0]}

        def forward_step(data_iterator, model):
            data, loss_mask = next(data_iterator)
            output = model(data)
            return output, partial(loss_func, loss_mask)


        forward_backward_func(forward_step_func=forward_step, ...)


    data_iterator (required): an iterator over the data, will be
        passed as is to forward_step_func. Expected to be a list of
        iterators in the case of interleaved pipeline parallelism.

    model (required): the actual model. Expected to be a list of modules in the case of interleaved
        pipeline parallelism. Must be a (potentially wrapped) megatron.core.models.MegatronModule.

    num_microbatches (int, required):
        The number of microbatches to go through

    seq_length (int, required): Sequence length of the current global batch. If this is a dual-stack
        transformer, this is the encoder's sequence length. This is ignored if variable_seq_lengths
        in the config is True. Otherwise, each microbatch in the current global batch size must use
        this sequence length.

    micro_batch_size (int, required): The number of sequences in a microbatch.

    decoder_seq_length (int, optional): The sequence length for the decoder in a dual-stack
        transformer. This is ignored for a single-stack transformer.

    forward_only (optional, default = False): Perform only the forward step

    collect_non_loss_data (optional, bool, default=False): TODO

    first_val_step (bool, optional): Is the first step of the validation phase. Used by
        Transformer Engine modules to only update their fp8 weights only on the first validation step.

    """
    pipeline_model_parallel_size = parallel_state.get_pipeline_model_parallel_world_size()
    if pipeline_model_parallel_size > 1:
        if parallel_state.get_virtual_pipeline_model_parallel_world_size() is not None:
            forward_backward_func = forward_backward_pipelining_with_interleaving
        else:
            forward_backward_func = forward_backward_pipelining_without_interleaving
    else:
        forward_backward_func = forward_backward_no_pipelining
    return forward_backward_func


def deallocate_output_tensor(out, deallocate_pipeline_outputs=False):
    '''Pseudo-deallocate (i.e., set to scalar) the output tensor's '.data' field.

    This method should be called right after the output tensor has been
    sent to the next pipeline stage. At this point, the output tensor is
    only useful for its '.grad_fn' field, and not its '.data'.
    '''
    if (out is None) or (not deallocate_pipeline_outputs):
        return
    assert isinstance(out, torch.Tensor), "expected Tensor, found %s." % type(out).__name__
    assert out._base is None, "counter-productive to free a view of another tensor."
    out.data = torch.empty((1,), device=out.device, dtype=out.dtype,)


def custom_backward(output, grad_output):
    '''Directly call C++ autograd engine.

    To make the 'deallocate_output_tensor' (above) optimization work, the C++
    autograd engine must be called directly, bypassing Pytorch's
    torch.autograd.backward. Pytorch's 'backward' checks that the output and
    grad have the same shape, while C++'s 'backward' does not.
    '''

    assert output.numel() == 1, "output should be pseudo-'freed' in schedule, to optimize memory"
    assert isinstance(output, torch.Tensor), "output == '%s'." % type(output).__name__
    assert isinstance(grad_output, (torch.Tensor, type(None))), (
        "grad_output == '%s'." % type(grad_output).__name__
    )

    # Handle scalar output
    if grad_output is None:
        assert output.numel() == 1, "implicit grad requires scalar output."
        grad_output = torch.ones_like(output, memory_format=torch.preserve_format,)

    # Call c++ engine [ see torch/csrc/autograd/python_engine.cpp ]
    Variable._execution_engine.run_backward(
        tensors=(output,),
        grad_tensors=(grad_output,),
        keep_graph=False,
        create_graph=False,
        inputs=tuple(),
        allow_unreachable=True,
        accumulate_grad=True,
    )


def set_current_microbatch(model, microbatch_id):
    decoder_exists = True
    decoder = None
    try:
        decoder = get_attr_wrapped_model(model, "decoder")
    except RuntimeError:
        decoder_exists = False
    if decoder_exists and decoder is not None:
        decoder.current_microbatch = microbatch_id


def forward_step(
    forward_step_func,
    data_iterator,
    model,
    num_microbatches,
    input_tensor,
    forward_data_store,
    config,
    collect_non_loss_data=False,
    checkpoint_activations_microbatch=None,
    is_first_microbatch=False,
    current_microbatch=None,
    args=None,
):

    """Forward step for passed-in model.

    If first stage, input tensor is obtained from data_iterator, otherwise
    passed-in input_tensor is used.

    Returns output tensor."""
    if config.timers is not None:
        config.timers('forward-compute', log_level=2).start()

    if is_first_microbatch and hasattr(model, 'set_is_first_microbatch'):
        model.set_is_first_microbatch()
    if current_microbatch is not None:
        set_current_microbatch(model, current_microbatch)

    unwrap_output_tensor = False
    if not isinstance(input_tensor, list):
        input_tensor = [input_tensor]
        unwrap_output_tensor = True

    # print(f"fwd | len(input_tensor):{len(input_tensor)}")
    # print(f"fwd | input_tensor:{input_tensor}")
    set_input_tensor = get_attr_wrapped_model(model, "set_input_tensor")
    set_input_tensor(input_tensor)

    if config.enable_autocast:
        context_manager = torch.autocast("cuda", dtype=config.autocast_dtype)
    else:
        context_manager = contextlib.nullcontext()
    with context_manager:
        if checkpoint_activations_microbatch is None:
            # 这里包含了dataload和fwd
            output_tensor, loss_func = forward_step_func(data_iterator, model)
        else:
            output_tensor, loss_func = forward_step_func(
                data_iterator, model, checkpoint_activations_microbatch
            )

    if parallel_state.is_pipeline_last_stage():
        # DP allreduce for the last stage.

        # loss allreduce (dp)
        # args.simu_micro_batch_ids["dp_allreduce"] += 1
        # record_name = args.simu_rank + ":loss:dp_allreduce:" + str(args.simu_micro_batch_ids["dp_allreduce"])
        # args.simu_stage_operations_trace.append(record_name)
        # args.simu_micro_batch_ids["dp_allreduce"] += 1
        # cmd = CMD(args.simu_rank, args.simu_state, "dp_allreduce", args.simu_micro_batch_ids["dp_allreduce"], 
        #           description="DP allreduce for the last stage", group_kind="dp")
        # args.stage_operations_trace[args.simu_rank].append(str(cmd))
        can_trace_loss_cmd = (
            args is not None
            and getattr(args, "simu_rank", None) is not None
            and getattr(args, "stage_operations_trace", None) is not None
            and getattr(args, "simu_micro_batch_ids", None) is not None
        )
        if can_trace_loss_cmd:
            cmd = CMD(
                rank_id=args.simu_rank,
                mg_state=args.simu_state,
                name_cmd="loss_func",
                use_cuda=True,
                stage_operations_trace_dict=args.stage_operations_trace,
                micro_batch_ids_dict=args.simu_micro_batch_ids,
                stage_id=args.simu_stage_id,
                simu_start=args.simu_start,
                description="loss_func, calculate and DP allreduce for the last stage",
                trace_start=args.trace_start,
                current_iter=args.current_iter,
                args=args,
            )
            CMD.set_current_cmd(cmd)
            with cmd, cmd.phase_range("compute"):
                if not collect_non_loss_data:
                    output_tensor = loss_func(output_tensor)
                    loss, loss_reduced = output_tensor
                    output_tensor = loss / num_microbatches
                    forward_data_store.append(loss_reduced)
                else:
                    data = loss_func(output_tensor, non_loss_data=True)
                    forward_data_store.append(data)
        else:
            if not collect_non_loss_data:
                output_tensor = loss_func(output_tensor)
                loss, loss_reduced = output_tensor
                output_tensor = loss / num_microbatches
                forward_data_store.append(loss_reduced)
            else:
                data = loss_func(output_tensor, non_loss_data=True)
                forward_data_store.append(data)

    if config.timers is not None:
        config.timers('forward-compute').stop()

    # Set the loss scale for the auxiliary loss of the MoE layer.
    # Since we use a trick to do backward on the auxiliary loss, we need to set the scale explicitly.
    if hasattr(config, 'num_moe_experts') and config.num_moe_experts is not None:
        # Calculate the loss scale based on the grad_scale_func if available, else default to 1.
        loss_scale = (
            config.grad_scale_func(torch.tensor(1.0, device=output_tensor.device))
            if config.grad_scale_func is not None
            else torch.tensor(1.0)
        )
        # Set the loss scale
        MoEAuxLossAutoScaler.set_loss_scale(loss_scale / num_microbatches)

    # If T5 model (or other model with encoder and decoder)
    # and in decoder stack, then send encoder_hidden_state
    # downstream as well.
    model_type = get_model_type(model)
    if (
        parallel_state.is_pipeline_stage_after_split()
        and model_type == ModelType.encoder_and_decoder
    ):
        return [output_tensor, input_tensor[-1]]
    if unwrap_output_tensor:
        return output_tensor
    return [output_tensor]


def backward_step(input_tensor, output_tensor, output_tensor_grad, model_type, config, args=None):
    """Backward step through passed-in output tensor.

    If last stage, output_tensor_grad is None, otherwise gradient of loss
    with respect to stage's output tensor.

    Returns gradient of loss with respect to input tensor (None if first
    stage)."""

    # NOTE: This code currently can handle at most one skip connection. It
    # needs to be modified slightly to support arbitrary numbers of skip
    # connections.

    if config.timers is not None:
        config.timers('backward-compute', log_level=2).start()

    # Retain the grad on the input_tensor.
    unwrap_input_tensor_grad = False
    if not isinstance(input_tensor, list):
        input_tensor = [input_tensor]
        unwrap_input_tensor_grad = True
    for x in input_tensor:
        if x is not None:
            x.retain_grad()

    if not isinstance(output_tensor, list):
        output_tensor = [output_tensor]
    if not isinstance(output_tensor_grad, list):
        output_tensor_grad = [output_tensor_grad]

    # Backward pass.
    if output_tensor_grad[0] is None and config.grad_scale_func is not None:
        output_tensor[0] = config.grad_scale_func(output_tensor[0])



    # torch.cuda.synchronize()
    # print(f"Rank {args.simu_rank} before bwd: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")


    cmd = CMD.get_current_cmd()
    provenance = cmd.autograd_provenance(output_tensor) if cmd is not None else contextlib.nullcontext()
    with provenance:
        if config.deallocate_pipeline_outputs:
            custom_backward(output_tensor[0], output_tensor_grad[0])
        else:
            torch.autograd.backward(output_tensor[0], grad_tensors=output_tensor_grad[0])

    # torch.cuda.synchronize()
    # print(f"Rank {args.simu_rank} after bwd: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")


    # Collect the grad of the input_tensor.
    input_tensor_grad = [None]
    if input_tensor is not None:
        input_tensor_grad = []
        for x in input_tensor:
            if x is None:
                input_tensor_grad.append(None)
            else:
                input_tensor_grad.append(x.grad)

    # Handle single skip connection if it exists (encoder_hidden_state in
    # model with encoder and decoder).
    if (
        parallel_state.get_pipeline_model_parallel_world_size() > 1
        and parallel_state.is_pipeline_stage_after_split()
        and model_type == ModelType.encoder_and_decoder
    ):
        if output_tensor_grad[1] is not None:
            input_tensor_grad[-1].add_(output_tensor_grad[1])
    if unwrap_input_tensor_grad:
        input_tensor_grad = input_tensor_grad[0]

    if config.timers is not None:
        config.timers('backward-compute').stop()

    return input_tensor_grad


def check_first_val_step(first_val_step, forward_only, cond):
    if (first_val_step is not None) and forward_only:
        return first_val_step and cond
    else:
        return cond


def forward_backward_no_pipelining(
    *,
    forward_step_func,
    data_iterator: Union[Iterator, List[Iterator]],
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    num_microbatches: int,
    seq_length: int,  # unused
    micro_batch_size: int,  # unused
    decoder_seq_length: int = None,  # unused
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: bool = None,
):
    """Run forward and backward passes with no pipeline parallelism
    (no inter-stage communication).

    Returns dictionary with losses.


    See get_forward_backward_func() for argument details
    """

    if isinstance(model, list):
        assert len(model) == 1, "non-pipeline-parallel schedule does not support model chunking"
        model = model[0]
    if isinstance(data_iterator, list):
        assert (
            len(data_iterator) == 1
        ), "non-pipeline-parallel schedule does not support model chunking"
        data_iterator = data_iterator[0]

    config = get_model_config(model)
    if config.timers is not None:
        config.timers('forward-backward', log_level=1).start(barrier=config.barrier_with_L1_time)

    no_sync_func = config.no_sync_func
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext

    model_type = get_model_type(model)
    runtime_args = get_args()
    can_trace_backward_cmd = (
        runtime_args is not None
        and getattr(runtime_args, "simu_rank", None) is not None
        and getattr(runtime_args, "stage_operations_trace", None) is not None
        and getattr(runtime_args, "simu_micro_batch_ids", None) is not None
    )

    def run_backward_with_optional_trace():
        if can_trace_backward_cmd:
            cmd = CMD(
                rank_id=runtime_args.simu_rank,
                mg_state=runtime_args.simu_state,
                name_cmd="backward_step",
                use_cuda=True,
                stage_operations_trace_dict=runtime_args.stage_operations_trace,
                micro_batch_ids_dict=runtime_args.simu_micro_batch_ids,
                stage_id=runtime_args.simu_stage_id,
                simu_start=runtime_args.simu_start,
                trace_start=runtime_args.trace_start,
                current_iter=runtime_args.current_iter,
                args=runtime_args,
            )
            CMD.set_current_cmd(cmd)
            with cmd:
                with cmd.phase_range("compute"):
                    backward_step(
                        input_tensor,
                        output_tensor,
                        output_tensor_grad,
                        model_type,
                        config,
                        runtime_args,
                    )
            return

        backward_step(
            input_tensor,
            output_tensor,
            output_tensor_grad,
            model_type,
            config,
            runtime_args,
        )

    forward_data_store = []
    input_tensor, output_tensor_grad = None, None
    with no_sync_func():
        for i in range(num_microbatches - 1):
            nvtx.range_push(f"nopipe_{i}_fwd")
            output_tensor = forward_step(
                forward_step_func,
                data_iterator,
                model,
                num_microbatches,
                input_tensor,
                forward_data_store,
                config,
                collect_non_loss_data,
                is_first_microbatch=check_first_val_step(first_val_step, forward_only, i == 0),
                current_microbatch=i,
            )
            nvtx.range_pop()
            
            if not forward_only:
                nvtx.range_push(f"nopipe_{i}_bwd")
                run_backward_with_optional_trace()
                nvtx.range_pop()

    # Run computation for last microbatch out of context handler (want to
    # synchronize gradients).
    nvtx.range_push("last_micro_nopipe_fwd")
    output_tensor = forward_step(
        forward_step_func,
        data_iterator,
        model,
        num_microbatches,
        input_tensor,
        forward_data_store,
        config,
        collect_non_loss_data,
        is_first_microbatch=check_first_val_step(
            first_val_step, forward_only, num_microbatches == 1
        ),
        current_microbatch=num_microbatches - 1,
    )
    nvtx.range_pop()

    if not forward_only:
        nvtx.range_push("last_micro_nopipe_bwd")
        run_backward_with_optional_trace()
        nvtx.range_pop()

    if config.timers is not None:
        config.timers('forward-backward').stop()

    if config.finalize_model_grads_func is not None and not forward_only:
        # Finalize model grads (perform full grad all-reduce / reduce-scatter for
        # data parallelism and layernorm all-reduce for sequence parallelism).
        nvtx.range_push("finalize_grads_func")
        config.finalize_model_grads_func([model], get_args())
        nvtx.range_pop()

    return forward_data_store


def forward_backward_pipelining_with_interleaving(
    *,
    forward_step_func,
    data_iterator: Union[Iterator, List[Iterator]],
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: int = None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: bool = None,
):
    """Run interleaved 1F1B schedule (model split into model chunks), with
    communication between pipeline stages as needed.

    Returns dictionary with losses if the last stage, empty dict otherwise."""
    assert isinstance(model, list), "interleaved pipeline parallelism expected model chunking"
    assert all(isinstance(chunk, torch.nn.Module) for chunk in model), "invalid model chunking"
    assert isinstance(
        data_iterator, list
    ), "interleaved pipeline parallelism expected each model chunk to have a data iterator"

    config = get_model_config(model[0])
    if config.overlap_p2p_comm and config.batch_p2p_comm:
        raise ValueError("Can not use both overlap_p2p_comm and batch_p2p_comm")

    if config.timers is not None:
        config.timers('forward-backward', log_level=1).start(barrier=config.barrier_with_L1_time)

    # Disable async grad reductions
    no_sync_func = config.no_sync_func
    if isinstance(no_sync_func, list):

        def multi_no_sync():
            stack = contextlib.ExitStack()
            for model_chunk_no_sync_func in config.no_sync_func:
                stack.enter_context(model_chunk_no_sync_func())
            return stack

        no_sync_func = multi_no_sync
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    if config.grad_sync_func is not None and not isinstance(config.grad_sync_func, list):
        config.grad_sync_func = [config.grad_sync_func for _ in model]

    if config.param_sync_func is not None and not isinstance(config.param_sync_func, list):
        config.param_sync_func = [config.param_sync_func for _ in model]

    def disable_grad_sync():
        """Disable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        """Enable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    # Model chunk IDs with synchronized grads
    synchronized_model_chunks = set()

    input_tensors = [[] for _ in range(len(model))]
    output_tensors = [[] for _ in range(len(model))]
    forward_data_store = []
    if not forward_only:
        output_tensor_grads = [[] for _ in range(len(model))]

    pipeline_parallel_size = parallel_state.get_pipeline_model_parallel_world_size()
    pipeline_parallel_rank = parallel_state.get_pipeline_model_parallel_rank()

    if num_microbatches % pipeline_parallel_size != 0:
        msg = f'number of microbatches ({num_microbatches}) is not divisible by '
        msg += f'pipeline-model-parallel-size ({pipeline_parallel_size}) '
        msg += 'when using interleaved schedule'
        raise RuntimeError(msg)

    model_type = get_model_type(model[0])
    if model_type == ModelType.encoder_and_decoder:
        raise RuntimeError("Interleaving is not supported with an encoder and decoder model.")

    if decoder_seq_length is not None and decoder_seq_length != seq_length:
        raise RuntimeError(
            "Interleaving is not supported with a different decoder sequence length."
        )

    tensor_shape = [seq_length, micro_batch_size, config.hidden_size]
    tensor_shape[0] = tensor_shape[0] // parallel_state.get_context_parallel_world_size()
    if config.sequence_parallel:
        tensor_shape[0] = tensor_shape[0] // parallel_state.get_tensor_model_parallel_world_size()

    # Compute number of warmup and remaining microbatches.
    num_model_chunks = len(model)
    total_num_microbatches = num_microbatches * num_model_chunks
    all_warmup_microbatches = False
    if forward_only:
        num_warmup_microbatches = total_num_microbatches
    else:
        # Run all forward passes and then all backward passes if number of
        # microbatches is just the number of pipeline stages.
        # Otherwise, perform (num_model_chunks-1)*pipeline_parallel_size on
        # all workers, followed by more microbatches after depending on
        # stage ID (more forward passes for earlier stages, later stages can
        # immediately start with 1F1B).
        if num_microbatches == pipeline_parallel_size:
            num_warmup_microbatches = total_num_microbatches
            all_warmup_microbatches = True
        else:
            num_warmup_microbatches = (pipeline_parallel_size - pipeline_parallel_rank - 1) * 2
            num_warmup_microbatches += (num_model_chunks - 1) * pipeline_parallel_size
            num_warmup_microbatches = min(num_warmup_microbatches, total_num_microbatches)
    num_microbatches_remaining = total_num_microbatches - num_warmup_microbatches

    # Checkpoint the activations of partial Transformer layers in a number of micro-batches
    # within the maximum outstanding micro-batch backpropagations.
    # Micro-batches with the ids less than 'num_microbatches_with_partial_activation_checkpoints'
    # checkpoint partial Transformer layers (or skip checkpointing) and
    # the rest of micro-batches within a window of micro-batches checkpoint
    # all Transformer layers. The window of micro-batches is set by the maximum
    # outstanding backpropagations and becomes smaller at later pipeline stages.
    # Please refer the appendix C in https://arxiv.org/pdf/2205.05198.pdf
    max_outstanding_backprops = None
    if config.num_microbatches_with_partial_activation_checkpoints is not None:
        max_outstanding_backprops = num_warmup_microbatches + 1

    # Synchronize params for first two model chunks
    if config.param_sync_func is not None:
        config.param_sync_func[0](model[0].parameters())
        config.param_sync_func[1](model[1].parameters())

    def get_model_chunk_id(microbatch_id, forward):
        """Helper method to get the model chunk ID given the iteration number."""
        microbatch_id_in_group = microbatch_id % (pipeline_parallel_size * num_model_chunks)
        model_chunk_id = microbatch_id_in_group // pipeline_parallel_size
        if not forward:
            model_chunk_id = num_model_chunks - model_chunk_id - 1
        return model_chunk_id

    def get_microbatch_id_in_model_chunk(iteration_id, forward):
        """Helper method to get the microbatch_id within model chunk given the iteration number."""
        assert forward
        iteration_group_id = iteration_id // (pipeline_parallel_size * num_model_chunks)
        microbatch_id_in_model_chunk = (iteration_group_id * pipeline_parallel_size) + (
            iteration_id % pipeline_parallel_size
        )
        return microbatch_id_in_model_chunk

    def is_first_microbatch_for_model_chunk(microbatch_id: int) -> bool:
        """Check if an iteration is the first for a model chunk."""
        microbatch_group_size = pipeline_parallel_size * num_model_chunks
        num_microbatch_groups = total_num_microbatches // microbatch_group_size
        microbatch_group_id = microbatch_id // microbatch_group_size
        microbatch_id_in_group = microbatch_id % microbatch_group_size
        if microbatch_group_id == 0:
            return microbatch_id_in_group % pipeline_parallel_size == 0
        else:
            return False

    def is_last_microbatch_for_model_chunk(microbatch_id: int) -> bool:
        """Check if an iteration is the last for a model chunk."""
        microbatch_group_size = pipeline_parallel_size * num_model_chunks
        num_microbatch_groups = total_num_microbatches // microbatch_group_size
        microbatch_group_id = microbatch_id // microbatch_group_size
        microbatch_id_in_group = microbatch_id % microbatch_group_size
        if microbatch_group_id == num_microbatch_groups - 1:
            return microbatch_id_in_group % pipeline_parallel_size == pipeline_parallel_size - 1
        else:
            return False

    def forward_step_helper(microbatch_id, current_microbatch, checkpoint_activations_microbatch):
        """Helper method to run forward step with model split into chunks
        (run set_virtual_pipeline_model_parallel_rank() before calling
        forward_step())."""
        model_chunk_id = get_model_chunk_id(microbatch_id, forward=True)
        parallel_state.set_virtual_pipeline_model_parallel_rank(model_chunk_id)

        # launch param synchronization for next model chunk
        # Note: Asynchronous communication tends to slow down compute.
        # To reduce idling from mismatched microbatch times, we launch
        # asynchronous communication at the same time across the
        # pipeline-parallel group.
        if config.param_sync_func is not None:
            param_sync_microbatch_id = microbatch_id + pipeline_parallel_rank
            if (
                param_sync_microbatch_id < total_num_microbatches
                and is_first_microbatch_for_model_chunk(param_sync_microbatch_id)
            ):
                param_sync_chunk_id = get_model_chunk_id(param_sync_microbatch_id, forward=True) + 1
                if 1 < param_sync_chunk_id < num_model_chunks:
                    config.param_sync_func[param_sync_chunk_id](
                        model[param_sync_chunk_id].parameters()
                    )

        # forward step
        if parallel_state.is_pipeline_first_stage():
            if len(input_tensors[model_chunk_id]) == len(output_tensors[model_chunk_id]):
                input_tensors[model_chunk_id].append(None)
        input_tensor = input_tensors[model_chunk_id][-1]

        output_tensor = forward_step(
            forward_step_func,
            data_iterator[model_chunk_id],
            model[model_chunk_id],
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            collect_non_loss_data,
            checkpoint_activations_microbatch,
            check_first_val_step(
                first_val_step, forward_only, is_first_microbatch_for_model_chunk(microbatch_id),
            ),
            current_microbatch=current_microbatch,
        )
        output_tensors[model_chunk_id].append(output_tensor)

        # if forward-only, no need to save tensors for a backward pass
        if forward_only:
            input_tensors[model_chunk_id].pop()
            output_tensors[model_chunk_id].pop()

        return output_tensor

    def backward_step_helper(microbatch_id):
        """Helper method to run backward step with model split into chunks
        (run set_virtual_pipeline_model_parallel_rank() before calling
        backward_step())."""
        model_chunk_id = get_model_chunk_id(microbatch_id, forward=False)
        parallel_state.set_virtual_pipeline_model_parallel_rank(model_chunk_id)

        # launch grad synchronization (default)
        if config.grad_sync_func is None and is_last_microbatch_for_model_chunk(microbatch_id):
            enable_grad_sync()
            synchronized_model_chunks.add(model_chunk_id)

        if parallel_state.is_pipeline_last_stage():
            if len(output_tensor_grads[model_chunk_id]) == 0:
                output_tensor_grads[model_chunk_id].append(None)
        input_tensor = input_tensors[model_chunk_id].pop(0)
        output_tensor = output_tensors[model_chunk_id].pop(0)
        output_tensor_grad = output_tensor_grads[model_chunk_id].pop(0)
        input_tensor_grad = backward_step(
            input_tensor, output_tensor, output_tensor_grad, model_type, config, get_args()
        )

        # launch grad synchronization (custom grad sync)
        # Note: Asynchronous communication tends to slow down compute.
        # To reduce idling from mismatched microbatch times, we launch
        # asynchronous communication at the same time across the
        # pipeline-parallel group.
        if config.grad_sync_func is not None:
            grad_sync_microbatch_id = microbatch_id - pipeline_parallel_rank
            if grad_sync_microbatch_id >= 0 and is_last_microbatch_for_model_chunk(
                grad_sync_microbatch_id
            ):
                grad_sync_chunk_id = get_model_chunk_id(grad_sync_microbatch_id, forward=False)
                enable_grad_sync()
                config.grad_sync_func[grad_sync_chunk_id](model[grad_sync_chunk_id].parameters())
                synchronized_model_chunks.add(grad_sync_chunk_id)
        disable_grad_sync()

        return input_tensor_grad

    # Run warmup forward passes.
    parallel_state.set_virtual_pipeline_model_parallel_rank(0)
    input_tensors[0].append(p2p_communication.recv_forward(tensor_shape, config))

    fwd_wait_handles = None
    bwd_wait_handles = None

    for k in range(num_warmup_microbatches):

        if fwd_wait_handles is not None:
            for req in fwd_wait_handles:
                req.wait()

        cur_model_chunk_id = get_model_chunk_id(k, forward=True)
        # Decide to checkpoint all layers' activations of the current micro-batch
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                k % max_outstanding_backprops
                >= config.num_microbatches_with_partial_activation_checkpoints
            )
        else:
            checkpoint_activations_microbatch = None

        current_microbatch = get_microbatch_id_in_model_chunk(k, forward=True)
        output_tensor = forward_step_helper(
            k, current_microbatch, checkpoint_activations_microbatch
        )

        # Determine if tensor should be received from previous stage.
        next_forward_model_chunk_id = get_model_chunk_id(k + 1, forward=True)
        recv_prev = True
        if parallel_state.is_pipeline_first_stage(ignore_virtual=True):
            if next_forward_model_chunk_id == 0:
                recv_prev = False
        if k == (total_num_microbatches - 1):
            recv_prev = False

        # Don't send tensor downstream if on last stage.
        if parallel_state.is_pipeline_last_stage():
            output_tensor = None

        # Send and receive tensors as appropriate (send tensors computed
        # in this iteration; receive tensors for next iteration).
        if not config.overlap_p2p_comm:
            if (
                k == (num_warmup_microbatches - 1)
                and not forward_only
                and not all_warmup_microbatches
            ):
                input_tensor_grad = None
                recv_next = True
                if parallel_state.is_pipeline_last_stage(ignore_virtual=True):
                    recv_next = False
                (
                    input_tensor,
                    output_tensor_grad,
                ) = p2p_communication.send_forward_backward_recv_forward_backward(
                    output_tensor,
                    input_tensor_grad,
                    recv_prev=recv_prev,
                    recv_next=recv_next,
                    tensor_shape=tensor_shape,
                    config=config,
                )
                output_tensor_grads[num_model_chunks - 1].append(output_tensor_grad)
            else:
                input_tensor = p2p_communication.send_forward_recv_forward(
                    output_tensor, recv_prev=recv_prev, tensor_shape=tensor_shape, config=config
                )
            input_tensors[next_forward_model_chunk_id].append(input_tensor)
        else:
            input_tensor, fwd_wait_handles = p2p_communication.send_forward_recv_forward(
                output_tensor,
                recv_prev=recv_prev,
                tensor_shape=tensor_shape,
                config=config,
                overlap_p2p_comm=True,
            )

            if (
                k == (num_warmup_microbatches - 1)
                and not forward_only
                and not all_warmup_microbatches
            ):
                input_tensor_grad = None
                recv_next = True
                if parallel_state.is_pipeline_last_stage(ignore_virtual=True):
                    recv_next = False

                (
                    output_tensor_grad,
                    bwd_wait_handles,
                ) = p2p_communication.send_backward_recv_backward(
                    input_tensor_grad,
                    recv_next=recv_next,
                    tensor_shape=tensor_shape,
                    config=config,
                    overlap_p2p_comm=True,
                )

                output_tensor_grads[num_model_chunks - 1].append(output_tensor_grad)
            input_tensors[next_forward_model_chunk_id].append(input_tensor)

        deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)

    # Run 1F1B in steady state.
    for k in range(num_microbatches_remaining):
        # Forward pass.
        forward_k = k + num_warmup_microbatches

        # Decide to checkpoint all layers' activations of the current micro-batch
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                forward_k % max_outstanding_backprops
                >= config.num_microbatches_with_partial_activation_checkpoints
            )
        else:
            checkpoint_activations_microbatch = None

        cur_model_chunk_id = get_model_chunk_id(forward_k, forward=True)
        current_microbatch = get_microbatch_id_in_model_chunk(forward_k, forward=True)
        if config.overlap_p2p_comm:
            if fwd_wait_handles is not None:
                for req in fwd_wait_handles:
                    req.wait()

            deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)

            output_tensor = forward_step_helper(
                forward_k, current_microbatch, checkpoint_activations_microbatch
            )

            # Determine if current stage has anything to send in either direction,
            # otherwise set tensor to None.
            forward_model_chunk_id = get_model_chunk_id(forward_k, forward=True)
            parallel_state.set_virtual_pipeline_model_parallel_rank(forward_model_chunk_id)

            # Last virtual stage no activation tensor to send
            if parallel_state.is_pipeline_last_stage():
                output_tensor = None

            # Determine if peers are sending, and where in data structure to put
            # received tensors.
            recv_prev = True
            if parallel_state.is_pipeline_first_stage(ignore_virtual=True):
                # First stage is ahead of last stage by (pipeline_parallel_size - 1).
                next_forward_model_chunk_id = get_model_chunk_id(
                    forward_k - (pipeline_parallel_size - 1), forward=True
                )
                if next_forward_model_chunk_id == (num_model_chunks - 1):
                    recv_prev = False
                next_forward_model_chunk_id += 1
            else:
                next_forward_model_chunk_id = get_model_chunk_id(forward_k + 1, forward=True)

            # If last iteration, don't receive; we already received one extra
            # before the start of the for loop.
            if k == (num_microbatches_remaining - 1):
                recv_prev = False

            # Send activation tensor to the next stage and receive activation tensor from the
            # previous stage
            input_tensor, fwd_wait_handles = p2p_communication.send_forward_recv_forward(
                output_tensor,
                recv_prev=recv_prev,
                tensor_shape=tensor_shape,
                config=config,
                overlap_p2p_comm=True,
            )
            # assert fwd_wait_handles is not None

            if bwd_wait_handles is not None:
                for req in bwd_wait_handles:
                    req.wait()

            # Backward pass.
            backward_k = k
            input_tensor_grad = backward_step_helper(backward_k)

            backward_model_chunk_id = get_model_chunk_id(backward_k, forward=False)
            parallel_state.set_virtual_pipeline_model_parallel_rank(backward_model_chunk_id)

            # First virtual stage no activation gradient tensor to send
            if parallel_state.is_pipeline_first_stage():
                input_tensor_grad = None

            # Determine if the current virtual stage has an activation gradient tensor to receive
            recv_next = True
            if parallel_state.is_pipeline_last_stage(ignore_virtual=True):
                # Last stage is ahead of first stage by (pipeline_parallel_size - 1).
                next_backward_model_chunk_id = get_model_chunk_id(
                    backward_k - (pipeline_parallel_size - 1), forward=False
                )
                if next_backward_model_chunk_id == 0:
                    recv_next = False
                next_backward_model_chunk_id -= 1
            else:
                next_backward_model_chunk_id = get_model_chunk_id(backward_k + 1, forward=False)

            output_tensor_grad, bwd_wait_handles = p2p_communication.send_backward_recv_backward(
                input_tensor_grad,
                recv_next=recv_next,
                tensor_shape=tensor_shape,
                config=config,
                overlap_p2p_comm=True,
            )

        else:  # no p2p overlap
            output_tensor = forward_step_helper(forward_k, checkpoint_activations_microbatch)

            # Backward pass.
            backward_k = k
            input_tensor_grad = backward_step_helper(backward_k)

            # Send output_tensor and input_tensor_grad, receive input_tensor
            # and output_tensor_grad.

            # Determine if current stage has anything to send in either direction,
            # otherwise set tensor to None.
            forward_model_chunk_id = get_model_chunk_id(forward_k, forward=True)
            parallel_state.set_virtual_pipeline_model_parallel_rank(forward_model_chunk_id)
            if parallel_state.is_pipeline_last_stage():
                output_tensor = None

            backward_model_chunk_id = get_model_chunk_id(backward_k, forward=False)
            parallel_state.set_virtual_pipeline_model_parallel_rank(backward_model_chunk_id)
            if parallel_state.is_pipeline_first_stage():
                input_tensor_grad = None

            # Determine if peers are sending, and where in data structure to put
            # received tensors.
            recv_prev = True
            if parallel_state.is_pipeline_first_stage(ignore_virtual=True):
                # First stage is ahead of last stage by (pipeline_parallel_size - 1).
                next_forward_model_chunk_id = get_model_chunk_id(
                    forward_k - (pipeline_parallel_size - 1), forward=True
                )
                if next_forward_model_chunk_id == (num_model_chunks - 1):
                    recv_prev = False
                next_forward_model_chunk_id += 1
            else:
                next_forward_model_chunk_id = get_model_chunk_id(forward_k + 1, forward=True)

            recv_next = True
            if parallel_state.is_pipeline_last_stage(ignore_virtual=True):
                # Last stage is ahead of first stage by (pipeline_parallel_size - 1).
                next_backward_model_chunk_id = get_model_chunk_id(
                    backward_k - (pipeline_parallel_size - 1), forward=False
                )
                if next_backward_model_chunk_id == 0:
                    recv_next = False
                next_backward_model_chunk_id -= 1
            else:
                next_backward_model_chunk_id = get_model_chunk_id(backward_k + 1, forward=False)

            # If last iteration, don't receive; we already received one extra
            # before the start of the for loop.
            if k == (num_microbatches_remaining - 1):
                recv_prev = False

            # Communicate tensors.
            (
                input_tensor,
                output_tensor_grad,
            ) = p2p_communication.send_forward_backward_recv_forward_backward(
                output_tensor,
                input_tensor_grad,
                recv_prev=recv_prev,
                recv_next=recv_next,
                tensor_shape=tensor_shape,
                config=config,
            )
            deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)

        # Put input_tensor and output_tensor_grad in data structures in the
        # right location.
        if recv_prev:
            input_tensors[next_forward_model_chunk_id].append(input_tensor)
        if recv_next:
            output_tensor_grads[next_backward_model_chunk_id].append(output_tensor_grad)

    deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)

    # Run cooldown backward passes (flush out pipeline).
    if not forward_only:
        if config.overlap_p2p_comm and bwd_wait_handles is not None:
            for wait_handle in bwd_wait_handles:
                wait_handle.wait()

        if all_warmup_microbatches:
            output_tensor_grads[num_model_chunks - 1].append(
                p2p_communication.recv_backward(tensor_shape, config=config)
            )
        for k in range(num_microbatches_remaining, total_num_microbatches):
            input_tensor_grad = backward_step_helper(k)
            next_backward_model_chunk_id = get_model_chunk_id(k + 1, forward=False)
            recv_next = True
            if parallel_state.is_pipeline_last_stage(ignore_virtual=True):
                if next_backward_model_chunk_id == (num_model_chunks - 1):
                    recv_next = False
            if k == (total_num_microbatches - 1):
                recv_next = False
            output_tensor_grads[next_backward_model_chunk_id].append(
                p2p_communication.send_backward_recv_backward(
                    input_tensor_grad, recv_next=recv_next, tensor_shape=tensor_shape, config=config
                )
            )

        # Launch any remaining grad reductions.
        enable_grad_sync()
        if config.grad_sync_func is not None:
            for model_chunk_id in range(num_model_chunks):
                if model_chunk_id not in synchronized_model_chunks:
                    config.grad_sync_func[model_chunk_id](model[model_chunk_id].parameters())
                    synchronized_model_chunks.add(model_chunk_id)

    if config.timers is not None:
        config.timers('forward-backward').stop()

    if config.finalize_model_grads_func is not None and not forward_only:
        # Finalize model grads (perform full grad all-reduce / reduce-scatter for
        # data parallelism, layernorm all-reduce for sequence parallelism, and
        # embedding all-reduce for pipeline parallelism).
        config.finalize_model_grads_func(model)

    return forward_data_store


def get_tensor_shapes(
    *,
    rank: int,
    model_type: ModelType,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: int,
    config,
):
    # Determine right tensor sizes (based on position of rank with respect to split
    # rank) and model size.
    # Send two tensors if model is T5 and rank is in decoder stage:
    #     first tensor is decoder (pre-transpose),
    #     second tensor is encoder (post-transpose).
    # If model is T5 and rank is at the boundary:
    #     send one tensor (post-transpose from encoder).
    # Otherwise, send one tensor (pre-transpose).
    tensor_shapes = []

    seq_length = seq_length // parallel_state.get_context_parallel_world_size()
    if model_type == ModelType.encoder_and_decoder:
        decoder_seq_length = decoder_seq_length // parallel_state.get_context_parallel_world_size()

    if config.sequence_parallel:
        seq_length = seq_length // parallel_state.get_tensor_model_parallel_world_size()
        if model_type == ModelType.encoder_and_decoder:
            decoder_seq_length = (
                decoder_seq_length // parallel_state.get_tensor_model_parallel_world_size()
            )

    if model_type == ModelType.encoder_and_decoder:
        if parallel_state.is_pipeline_stage_before_split(rank):
            tensor_shapes.append((seq_length, micro_batch_size, config.hidden_size))
        else:
            tensor_shapes.append((decoder_seq_length, micro_batch_size, config.hidden_size))
            tensor_shapes.append((seq_length, micro_batch_size, config.hidden_size))
    else:
        tensor_shapes.append((seq_length, micro_batch_size, config.hidden_size))
    return tensor_shapes


def recv_forward(tensor_shapes, config):
    input_tensors = []
    for tensor_shape in tensor_shapes:
        if tensor_shape is None:
            input_tensors.append(None)
        else:
            input_tensors.append(p2p_communication.recv_forward(tensor_shape, config))
    return input_tensors


def recv_backward(tensor_shapes, config):
    output_tensor_grads = []
    for tensor_shape in tensor_shapes:
        if tensor_shape is None:
            output_tensor_grads.append(None)
        else:
            output_tensor_grads.append(p2p_communication.recv_backward(tensor_shape, config))
    return output_tensor_grads


def send_forward(output_tensors, tensor_shapes, config):
    if not isinstance(output_tensors, list):
        output_tensors = [output_tensors]
    for (output_tensor, tensor_shape) in zip(output_tensors, tensor_shapes):
        if tensor_shape is None:
            continue
        p2p_communication.send_forward(output_tensor, config)


def send_backward(input_tensor_grads, tensor_shapes, config):
    if not isinstance(input_tensor_grads, list):
        input_tensor_grads = [input_tensor_grads]
    for (input_tensor_grad, tensor_shape) in zip(input_tensor_grads, tensor_shapes):
        if tensor_shape is None:
            continue
        p2p_communication.send_backward(input_tensor_grad, config)


def send_forward_recv_backward(output_tensors, tensor_shapes, config):
    if not isinstance(output_tensors, list):
        output_tensors = [output_tensors]
    output_tensor_grads = []
    for (output_tensor, tensor_shape) in zip(output_tensors, tensor_shapes):
        if tensor_shape is None:
            output_tensor_grads.append(None)
            continue
        output_tensor_grad = p2p_communication.send_forward_recv_backward(
            output_tensor, tensor_shape, config
        )
        output_tensor_grads.append(output_tensor_grad)
    return output_tensor_grads


def send_backward_recv_forward(input_tensor_grads, tensor_shapes, config):
    if not isinstance(input_tensor_grads, list):
        input_tensor_grads = [input_tensor_grads]
    input_tensors = []
    for (input_tensor_grad, tensor_shape) in zip(input_tensor_grads, tensor_shapes):
        if tensor_shape is None:
            input_tensors.append(None)
            continue
        input_tensor = p2p_communication.send_backward_recv_forward(
            input_tensor_grad, tensor_shape, config
        )
        input_tensors.append(input_tensor)
    return input_tensors


def forward_backward_pipelining_without_interleaving(
    *,
    forward_step_func,
    data_iterator: Union[Iterator, List[Iterator]],
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: int = None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: bool = None,
):
    """Run non-interleaved 1F1B schedule, with communication between pipeline
    stages.

    Returns dictionary with losses if the last stage, empty dict otherwise."""

    args = get_args()

    # TODO: 如何"model chunking"?
    if isinstance(model, list):
        assert (
            len(model) == 1
        ), "non-interleaved pipeline parallelism does not support model chunking"
        model = model[0]
    if isinstance(data_iterator, list):
        assert (
            len(data_iterator) == 1
        ), "non-pipeline-parallel schedule does not support model chunking"
        data_iterator = data_iterator[0]

    config = get_model_config(model)
    if config.overlap_p2p_comm:
        raise ValueError(
            "Non-interleaved pipeline parallelism does not support overlapping p2p communication"
        )

    if config.timers is not None:
        config.timers('forward-backward', log_level=1).start(barrier=config.barrier_with_L1_time)

    # Disable async grad reductions
    no_sync_func = config.no_sync_func
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    def disable_grad_sync():
        """Disable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        """Enable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    # Compute number of warmup microbatches.
    # num_warmup_microbatches == 0 时，是last stage；
    # TODO: get_stage_id(world_rank)
    num_warmup_microbatches = (
        parallel_state.get_pipeline_model_parallel_world_size()
        - parallel_state.get_pipeline_model_parallel_rank()
        - 1
    )
    num_warmup_microbatches = min(num_warmup_microbatches, num_microbatches)
    num_microbatches_remaining = num_microbatches - num_warmup_microbatches

    # Checkpoint the activations of partial Transformer layers in a number of micro-batches
    # within the maximum outstanding micro-batch backpropagations.
    # Micro-batches with the ids less than 'num_microbatches_with_partial_activation_checkpoints'
    # checkpoint partial Transformer layers (or skip checkpointing) and
    # the rest of micro-batches within a window of micro-batches checkpoint
    # all Transformer layers. The window of micro-batches is set by the maximum
    # outstanding backpropagations and becomes smaller at later pipeline stages.
    # Please refer the appendix C in https://arxiv.org/pdf/2205.05198.pdf
    max_outstanding_backprops = None
    if config.num_microbatches_with_partial_activation_checkpoints is not None:
        max_outstanding_backprops = num_warmup_microbatches + 1

    model_type = get_model_type(model)
    
    # stage id
    rank = parallel_state.get_pipeline_model_parallel_rank()
    # args.simu_rank = str(torch.distributed.get_rank())

    # try:
    #     # model_parallel_group = torch.distributed.get_rank(parallel_state.get_model_parallel_group())
    #     # pipeline_model_parallel_group = torch.distributed.get_rank(parallel_state.get_pipeline_model_parallel_group())
    #     # data_parallel_group = torch.distributed.get_rank(parallel_state.get_data_parallel_group())
    #     # tensor_model_parallel_group = torch.distributed.get_rank(parallel_state.get_tensor_model_parallel_group())
        
    #     # print(f"rank: {rank}, model_parallel_group = {model_parallel_group}")
    #     # print(f"rank: {rank}, pipeline_model_parallel_group = {pipeline_model_parallel_group}")
    #     # print(f"rank: {rank}, data_parallel_group= {data_parallel_group}")
    #     # print(f"rank: {rank}, tensor_model_parallel_group = {tensor_model_parallel_group}")
    #     print(f"world_rank: {args.simu_rank}, stage_id: {rank}, num_microbatches: {num_microbatches}, num_warmup_microbatches: {num_warmup_microbatches}, num_microbatches_remaining: {num_microbatches_remaining}, parallel_state.get_pipeline_model_parallel_world_size(): {parallel_state.get_pipeline_model_parallel_world_size()}")
    # except:
    #     print("3D group info cannot be obtained...")
        
    recv_tensor_shapes = get_tensor_shapes(
        rank=rank - 1,
        model_type=model_type,
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=decoder_seq_length,
        config=config,
    )
    send_tensor_shapes = get_tensor_shapes(
        rank=rank,
        model_type=model_type,
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=decoder_seq_length,
        config=config,
    )
    # print(f"test | recv_tensor_shapes:{recv_tensor_shapes}, send_tensor_shapes:{send_tensor_shapes}")

    # Input, output tensors only need to be saved when doing backward passes
    input_tensors = None
    output_tensors = None
    if not forward_only:
        input_tensors = []
        output_tensors = []
    forward_data_store = []

    args = get_args()


    ''' ------------------------------------------- warmup state -----------------------------------------'''
    # Run warmup forward passes.
    # last stage 不存在warmup阶段的，num_warmup_microbatches 是 0；num_warmup_microbatches = PP_size - PP_rank - 1
    args.simu_state = "warmup"
    for i in range(num_warmup_microbatches):
        # Decide to checkpoint all layers' activations of the current micro-batch
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                i % max_outstanding_backprops
                >= config.num_microbatches_with_partial_activation_checkpoints
            )
        else:
            checkpoint_activations_microbatch = None
            
        # p2p_communication.recv_forward 中有 config.timers('forward-recv', log_level=2).start()
        ''' 1. recv_forward '''
        nvtx_add_label_micro_batch_id = None
        if not parallel_state.is_pipeline_first_stage(ignore_virtual=True):
            # args.simu_micro_batch_ids["recv_forward"] += 1
            # record_name = str(args.simu_rank) + ":warmup:recv_forward:" + str(args.simu_micro_batch_ids["recv_forward"])
            # args.simu_stage_operations_trace.append(record_name)
            # args.simu_micro_batch_ids["recv_forward"] += 1
            # cmd = CMD(args.simu_rank, "warmup", "recv_forward", args.simu_micro_batch_ids["recv_forward"], stage_operations_trace=args.stage_operations_trace, stage_id=args.simu_stage_id)
            # args.stage_operations_trace[args.simu_rank].append(str(cmd))
            cmd = CMD(
                rank_id=args.simu_rank,
                mg_state=args.simu_state,
                name_cmd="recv_forward",
                use_cuda=True,
                stage_operations_trace_dict=args.stage_operations_trace,
                micro_batch_ids_dict=args.simu_micro_batch_ids,
                stage_id=args.simu_stage_id,
                simu_start=args.simu_start,
                trace_start=args.trace_start,
                group_kind="pp",
                input__shape=recv_tensor_shapes[0],
                input__dtype=config.pipeline_dtype,
                current_iter=args.current_iter,
                args=args
            )
            assert isinstance(recv_tensor_shapes, list) and len(recv_tensor_shapes) == 1
            nvtx_add_label_micro_batch_id = str(args.simu_micro_batch_ids["recv_forward"])
            with cmd:
                nvtx.range_push(f"{args.simu_rank}_wm_recv_forward_{nvtx_add_label_micro_batch_id}")
                input_tensor = recv_forward(recv_tensor_shapes, config)
                nvtx.range_pop()
        else:
            # 还是让recv_forward来处理,区别在于没有cmd wrap, 可以跳过cmd的计时处理.
            input_tensor = recv_forward(recv_tensor_shapes, config)

        ''' 2. forward_step '''
        # TODO: first stage的loadbatch耗时？
        # args.simu_micro_batch_ids["forward_step"] += 1
        # record_name = str(rank) + ":warmup:forward_step:" + str(args.simu_micro_batch_ids["forward_step"])
        # args.simu_stage_operations_trace.append(record_name)
        nvtx_add_label_micro_batch_id = str(args.simu_micro_batch_ids["forward_step"])
        nvtx.range_push(f"{args.simu_rank}_wm_mixed_forward_step_{nvtx_add_label_micro_batch_id}")
        output_tensor = forward_step(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            collect_non_loss_data,
            checkpoint_activations_microbatch,
            check_first_val_step(first_val_step, forward_only, i == 0),
            current_microbatch=i,
            args=args
        )
        nvtx.range_pop()
        assert output_tensor is not None, "output_tensor of forward_step is None."
        
        ''' 3. send_forward '''
        nvtx_add_label_micro_batch_id = None
        if not parallel_state.is_pipeline_last_stage(ignore_virtual=True):
            # args.simu_micro_batch_ids["send_forward"] += 1
            # record_name = str(args.simu_rank) + ":warmup:send_forward:" + str(args.simu_micro_batch_ids["send_forward"])
            # args.simu_stage_operations_trace.append(record_name)
            # print(f"output_tensor.shape:{output_tensor[0].shape}, send_tensor_shapes:{send_tensor_shapes}")
            cmd = CMD(
                rank_id=args.simu_rank,
                mg_state=args.simu_state,
                name_cmd="send_forward",
                use_cuda=True,
                stage_operations_trace_dict=args.stage_operations_trace,
                micro_batch_ids_dict=args.simu_micro_batch_ids,
                stage_id=args.simu_stage_id,
                simu_start=args.simu_start,
                trace_start=args.trace_start,
                group_kind="pp",
                input__shape=output_tensor[0].shape,
                input__dtype=config.pipeline_dtype,
                current_iter=args.current_iter,
                args=args
            )
            assert isinstance(output_tensor,list) and len(output_tensor) == 1
            nvtx_add_label_micro_batch_id = str(args.simu_micro_batch_ids["send_forward"])
            with cmd:
                nvtx.range_push(f"{args.simu_rank}_wm_send_forward_{nvtx_add_label_micro_batch_id}")
                send_forward(output_tensor, send_tensor_shapes, config)
                nvtx.range_pop()

        
        ''' ?. store input/output tensor '''
        if not forward_only:
            input_tensors.append(input_tensor) # 保存上游激活
            output_tensors.append(output_tensor) # 保存当前fwd的激活
            deallocate_output_tensor(output_tensor[0], config.deallocate_pipeline_outputs)

    ''' ------------------------------------------- warmup state -----------------------------------------'''
    # Before running 1F1B, need to receive first forward tensor.
    # If all microbatches are run in warmup / cooldown phase, then no need to
    # receive this tensor here.
    # 1F1B开始前获取 (last stage - 1)上send的activation
    args.simu_state = "help"
    if num_microbatches_remaining > 0:
        nvtx_add_label_micro_batch_id = None
        if not parallel_state.is_pipeline_first_stage(ignore_virtual=True):
            # args.simu_micro_batch_ids["recv_forward"] += 1
            # record_name = str(args.simu_rank) + ":help:recv_forward:" + str(args.simu_micro_batch_ids["recv_forward"])
            # args.simu_stage_operations_trace.append(record_name)
            cmd = CMD(
                rank_id=args.simu_rank,
                mg_state=args.simu_state,
                name_cmd="recv_forward",
                use_cuda=True,
                stage_operations_trace_dict=args.stage_operations_trace,
                micro_batch_ids_dict=args.simu_micro_batch_ids,
                stage_id=args.simu_stage_id,
                simu_start=args.simu_start,
                trace_start=args.trace_start,
                group_kind="pp",
                input__shape=recv_tensor_shapes[0],
                input__dtype=config.pipeline_dtype,
                current_iter=args.current_iter,
                args=args
            )
            assert isinstance(recv_tensor_shapes,list) and len(recv_tensor_shapes) == 1

            nvtx_add_label_micro_batch_id = str(args.simu_micro_batch_ids["recv_forward"])
            with cmd:
                nvtx.range_push(f"{args.simu_rank}_hp_recv_forward_{nvtx_add_label_micro_batch_id}")
                input_tensor = recv_forward(recv_tensor_shapes, config)
                # args.simu_micro_batch_ids["recv_forward"] += 1 if not parallel_state.is_pipeline_first_stage else 0
                nvtx.range_pop()
        else:
            input_tensor = recv_forward(recv_tensor_shapes, config)
    ''' ------------------------------------------- steady state -----------------------------------------'''
    # Run 1F1B in steady state.
    args.simu_state = "steady"
    for i in range(num_microbatches_remaining):
        last_iteration = i == (num_microbatches_remaining - 1)

        # Decide to checkpoint all layers' activations of the current micro-batch
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                (i + num_warmup_microbatches) % max_outstanding_backprops
            ) >= config.num_microbatches_with_partial_activation_checkpoints
        else:
            checkpoint_activations_microbatch = None
            
        ''' 1. forward_step '''
        # args.simu_micro_batch_ids["forward_step"] += 1
        # record_name = str(rank) + ":steady:forward_step:" + str(args.simu_micro_batch_ids["forward_step"])
        # args.simu_stage_operations_trace.append(record_name)
        nvtx_add_label_micro_batch_id = str(args.simu_micro_batch_ids["forward_step"])
        nvtx.range_push(f"{args.simu_rank}_sd_mixed_forward_step_{nvtx_add_label_micro_batch_id}")
        output_tensor = forward_step(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            collect_non_loss_data,
            checkpoint_activations_microbatch,
            check_first_val_step(
                first_val_step, forward_only, (i == 0) and (num_warmup_microbatches == 0)
            ),
            current_microbatch=i + num_warmup_microbatches,
            args=args
        )
        nvtx.range_pop()
        assert output_tensor is not None, "output_tensor of forward_step is None"
        
        ''' 2. send_forward_recv_backward '''
        # send_forward_recv_backward 和 forward_step 可以并行可以异步吗？
        # Note: 串行过程，先send后recv，comm.和comp.不重叠（通信是阻塞式的，but why？）
        if forward_only:
            send_forward(output_tensor, send_tensor_shapes, config)
            if not last_iteration:
                input_tensor = recv_forward(recv_tensor_shapes, config)
        else:
            nvtx_add_label_micro_batch_id = None
            if not parallel_state.is_pipeline_last_stage(ignore_virtual=True):
                # args.simu_micro_batch_ids["send_forward"] += 1
                # record_name = str(args.simu_rank) + ":steady:send_forward:" + str(args.simu_micro_batch_ids["send_forward"])
                # args.simu_stage_operations_trace.append(record_name)
                cmd_send = CMD(
                    rank_id=args.simu_rank,
                    mg_state=args.simu_state,
                    name_cmd="send_forward",
                    use_cuda=True,
                    stage_operations_trace_dict=args.stage_operations_trace,
                    micro_batch_ids_dict=args.simu_micro_batch_ids,
                    stage_id=args.simu_stage_id,
                    simu_start=args.simu_start,
                    trace_start=args.trace_start,
                    group_kind="pp",
                    input__shape=output_tensor[0].shape,
                    input__dtype=config.pipeline_dtype,
                    current_iter=args.current_iter,
                    args=args
                )
                cmd_recv = CMD(
                    rank_id=args.simu_rank,
                    mg_state=args.simu_state,
                    name_cmd="recv_backward",
                    use_cuda=True,
                    stage_operations_trace_dict=args.stage_operations_trace,
                    micro_batch_ids_dict=args.simu_micro_batch_ids,
                    stage_id=args.simu_stage_id,
                    simu_start=args.simu_start,
                    trace_start=args.trace_start,
                    group_kind="pp",
                    input__shape=send_tensor_shapes[0],
                    input__dtype=config.pipeline_dtype,
                    current_iter=args.current_iter,
                    args=args
                )
                assert isinstance(output_tensor,list) and len(output_tensor) == 1 and isinstance(send_tensor_shapes,list) and len(send_tensor_shapes) == 1
                # args.simu_micro_batch_ids["recv_backward"] += 1
                # record_name = str(args.simu_rank) + ":steady:recv_backward:" + str(args.simu_micro_batch_ids["recv_backward"])
                # args.simu_stage_operations_trace.append(record_name)
                nvtx_add_label_micro_batch_id = str(args.simu_micro_batch_ids["send_forward"]) + "_" + str(args.simu_micro_batch_ids["recv_backward"])
                with cmd_send:
                    nvtx.range_push(f"{args.simu_rank}_sd_send_fwd_recv_bwd_{nvtx_add_label_micro_batch_id}")
                    output_tensor_grad = send_forward_recv_backward(
                        output_tensor, send_tensor_shapes, config
                    )
                    nvtx.range_pop()
                cmd_recv.no_trace_update(cmd_send.duration, cmd_send.time_stamp) # 传入duration更新
            else:
                output_tensor_grad = send_forward_recv_backward(
                    output_tensor, send_tensor_shapes, config
                )

            # Add input_tensor and output_tensor to end of list.
            input_tensors.append(input_tensor)
            output_tensors.append(output_tensor)
            deallocate_output_tensor(output_tensor[0], config.deallocate_pipeline_outputs)

            # Pop input_tensor and output_tensor from the start of the list for
            # the backward pass.
            # 处理最早加入的micro-batch（进行bwd）
            input_tensor = input_tensors.pop(0)
            output_tensor = output_tensors.pop(0)

            # Enable grad sync for the last microbatch in the batch if the full
            # backward pass completes in the 1F1B stage.
            if num_warmup_microbatches == 0 and last_iteration:
                if config.grad_sync_func is None or rank == 0:
                    enable_grad_sync()

            ''' 3. backward_step '''
            # bwd_n进行的input需求：fwd_n的input和output + output_tensor_grad (from next stage)
            # args.simu_micro_batch_ids["backward_step"] += 1
            # record_name = str(args.simu_rank) + ":steady:backward_step:" + str(args.simu_micro_batch_ids["backward_step"])
            # args.simu_stage_operations_trace.append(record_name)
            cmd = CMD(
                rank_id=args.simu_rank,
                mg_state=args.simu_state,
                name_cmd="backward_step",
                use_cuda=True,
                stage_operations_trace_dict=args.stage_operations_trace,
                micro_batch_ids_dict=args.simu_micro_batch_ids,
                stage_id=args.simu_stage_id,
                simu_start=args.simu_start,
                trace_start=args.trace_start,
                current_iter=args.current_iter,
                args=args
            )
            # token = current_cmd_var.set(cmd)
            CMD.set_current_cmd(cmd)
            nvtx_add_label_micro_batch_id = str(args.simu_micro_batch_ids["backward_step"])
            with cmd:
                with cmd.phase_range("compute"):
                    nvtx.range_push(f"{args.simu_rank}_sd_backward_step_{nvtx_add_label_micro_batch_id}")
                    input_tensor_grad = backward_step(
                        input_tensor, output_tensor, output_tensor_grad, model_type, config, args
                    )
                    nvtx.range_pop()
            # current_cmd_var.reset(token)
            # print(f"rank:{args.simu_rank}, bwd_subop num: {len(cmd.sub_operations)}, bwd_subop: {cmd.sub_operations}")
            assert input_tensor_grad is not None, "input_tensor_grad of backward_step is None"
            
            ''' 4. send_backward / send_backward_recv_forward '''
            if last_iteration:
                input_tensor = None
                nvtx_add_label_micro_batch_id = None
                if not parallel_state.is_pipeline_first_stage(ignore_virtual=True):
                    # args.simu_micro_batch_ids["send_backward"] += 1
                    # record_name = str(args.simu_rank) + ":steady:send_backward:" + str(args.simu_micro_batch_ids["send_backward"])
                    # args.simu_stage_operations_trace.append(record_name)
                    cmd = CMD(
                        rank_id=args.simu_rank,
                        mg_state=args.simu_state,
                        name_cmd="send_backward",
                        use_cuda=True,
                        stage_operations_trace_dict=args.stage_operations_trace,
                        micro_batch_ids_dict=args.simu_micro_batch_ids,
                        stage_id=args.simu_stage_id,
                        simu_start=args.simu_start,
                        trace_start=args.trace_start,
                        group_kind="pp",
                        input__shape=input_tensor_grad[0].shape,
                        input__dtype=config.pipeline_dtype,
                        current_iter=args.current_iter,
                        args=args
                    )
                    assert isinstance(output_tensor,list) and len(output_tensor) == 1
                    nvtx_add_label_micro_batch_id = str(args.simu_micro_batch_ids["send_backward"])
                    with cmd:
                        nvtx.range_push(f"{args.simu_rank}_sd_send_backward_{nvtx_add_label_micro_batch_id}")
                        send_backward(input_tensor_grad, recv_tensor_shapes, config)
                        # args.simu_micro_batch_ids["send_backward"] += 1 if not parallel_state.is_pipeline_first_stage else 0
                        nvtx.range_pop()
            else:
                nvtx_add_label_micro_batch_id = None
                if not parallel_state.is_pipeline_first_stage(ignore_virtual=True):
                    # args.simu_micro_batch_ids["send_backward"] += 1
                    # record_name = str(args.simu_rank) + ":steady:send_backward:" + str(args.simu_micro_batch_ids["send_backward"])
                    # args.simu_stage_operations_trace.append(record_name)
                    cmd_send = CMD(
                        rank_id=args.simu_rank,
                        mg_state=args.simu_state,
                        name_cmd="send_backward",
                        use_cuda=True,
                        stage_operations_trace_dict=args.stage_operations_trace,
                        micro_batch_ids_dict=args.simu_micro_batch_ids,
                        stage_id=args.simu_stage_id,
                        simu_start=args.simu_start,
                        trace_start=args.trace_start,
                        group_kind="pp",
                        input__shape=input_tensor_grad[0].shape,
                        input__dtype=config.pipeline_dtype,
                        current_iter=args.current_iter,
                        args=args
                    )
                    cmd_recv = CMD(
                        rank_id=args.simu_rank,
                        mg_state=args.simu_state,
                        name_cmd="recv_forward",
                        use_cuda=True,
                        stage_operations_trace_dict=args.stage_operations_trace,
                        micro_batch_ids_dict=args.simu_micro_batch_ids,
                        stage_id=args.simu_stage_id,
                        simu_start=args.simu_start,
                        trace_start=args.trace_start,
                        group_kind="pp",
                        input__shape=recv_tensor_shapes[0],
                        input__dtype=config.pipeline_dtype,
                        current_iter=args.current_iter,
                        args=args
                    )
                    # args.simu_micro_batch_ids["recv_forward"] += 1
                    # record_name = str(args.simu_rank) + ":steady:recv_forward:" + str(args.simu_micro_batch_ids["recv_forward"])
                    # args.simu_stage_operations_trace.append(record_name)
                    assert isinstance(input_tensor_grad,list) and len(input_tensor_grad) == 1 and isinstance(recv_tensor_shapes,list) and len(recv_tensor_shapes) == 1

                    nvtx_add_label_micro_batch_id = str(args.simu_micro_batch_ids["send_backward"]) + "_" + str(args.simu_micro_batch_ids["recv_forward"])
                    with cmd_send:
                        nvtx.range_push(f"{args.simu_rank}_sd_send_bwd_recv_fwd_{nvtx_add_label_micro_batch_id}")
                        input_tensor = send_backward_recv_forward(
                            input_tensor_grad, recv_tensor_shapes, config
                        )
                        nvtx.range_pop()
                    cmd_recv.no_trace_update(cmd_send.duration, cmd_send.time_stamp) # 传入duration更新
                else:
                    input_tensor = send_backward_recv_forward(
                        input_tensor_grad, recv_tensor_shapes, config
                    )
    ''' ------------------------------------------- steady state -----------------------------------------'''
    
    ''' ------------------------------------------- cooldown state -----------------------------------------'''
    # Run cooldown backward passes.
    args.simu_state = "cooldown"
    if not forward_only:
        for i in range(num_warmup_microbatches):

            # Enable async grad reduction in the last backward pass
            # Note: If grad sync function is provided, only enable
            # async grad reduction in first pipeline stage. Other
            # pipeline stages do grad reduction during pipeline
            # bubble.
            # 最后一个批次
            if i == num_warmup_microbatches - 1:
                # overlap-reduce未启用(该情况未分桶，本身也不会启动grad同步)，或为first stage，允许启动梯度同步
                if config.grad_sync_func is None or rank == 0:
                    enable_grad_sync()

            input_tensor = input_tensors.pop(0)
            output_tensor = output_tensors.pop(0)

            ''' 1. recv_backward '''
            nvtx_add_label_micro_batch_id = None
            if not parallel_state.is_pipeline_last_stage(ignore_virtual=True):
                # args.simu_micro_batch_ids["recv_backward"] += 1
                # record_name = str(args.simu_rank) + ":cooldown:recv_backward:" + str(args.simu_micro_batch_ids["recv_backward"])
                # args.simu_stage_operations_trace.append(record_name)
                cmd = CMD(
                    rank_id=args.simu_rank,
                    mg_state=args.simu_state,
                    name_cmd="recv_backward",
                    use_cuda=True,
                    stage_operations_trace_dict=args.stage_operations_trace,
                    micro_batch_ids_dict=args.simu_micro_batch_ids,
                    stage_id=args.simu_stage_id,
                    simu_start=args.simu_start,
                    trace_start=args.trace_start,
                    group_kind="pp",
                    input__shape=send_tensor_shapes[0],
                    input__dtype=config.pipeline_dtype,
                    current_iter=args.current_iter,
                    args=args
                )
                assert isinstance(send_tensor_shapes,list) and len(send_tensor_shapes) == 1

                nvtx_add_label_micro_batch_id = str(args.simu_micro_batch_ids["recv_backward"])
                with cmd:
                    nvtx.range_push(f"{args.simu_rank}_co_recv_backward_{nvtx_add_label_micro_batch_id}")
                    output_tensor_grad = recv_backward(send_tensor_shapes, config)
                    # args.simu_micro_batch_ids["recv_backward"] += 1 if not parallel_state.is_pipeline_first_stage else 0
                    nvtx.range_pop()
            else:
                output_tensor_grad = recv_backward(send_tensor_shapes, config)

            ''' 2. backward_step '''
            # args.simu_micro_batch_ids["backward_step"] += 1
            # record_name = str(args.simu_rank) + ":cooldown:backward_step:" + str(args.simu_micro_batch_ids["backward_step"])
            # args.simu_stage_operations_trace.append(record_name)
            cmd = CMD(
                rank_id=args.simu_rank,
                mg_state=args.simu_state,
                name_cmd="backward_step",
                use_cuda=True,
                stage_operations_trace_dict=args.stage_operations_trace,
                micro_batch_ids_dict=args.simu_micro_batch_ids,
                stage_id=args.simu_stage_id,
                simu_start=args.simu_start,
                trace_start=args.trace_start,
                current_iter=args.current_iter,
                args=args
            )
            CMD.set_current_cmd(cmd)
            # token = current_cmd_var.set(cmd)
            nvtx_add_label_micro_batch_id = str(args.simu_micro_batch_ids["backward_step"])
            with cmd:
                with cmd.phase_range("compute"):
                    nvtx.range_push(f"{args.simu_rank}_co_backward_step_{nvtx_add_label_micro_batch_id}")
                    input_tensor_grad = backward_step(
                        input_tensor, output_tensor, output_tensor_grad, model_type, config, args
                    )
                    nvtx.range_pop()
            # print(f"rank:{args.simu_rank}, bwd_subop num: {len(cmd.sub_operations)}, bwd_subop: {cmd.sub_operations}")

            assert input_tensor_grad is not None, "input_tensor_grad of backward_step is None"
            # print(f"test part | input_tensor_grad:{input_tensor_grad}")
            if isinstance(input_tensor_grad, list):
                # print(f"test | input_tensor_grad[0]:{input_tensor_grad[0]}")
                if input_tensor_grad[0] is not None:
                    input__shape = input_tensor_grad[0].shape
                    assert len(input_tensor_grad) == 1
            else:
                input__shape = input_tensor_grad.shape

            ''' 3. send_backward '''
            nvtx_add_label_micro_batch_id = None
            if not parallel_state.is_pipeline_first_stage(ignore_virtual=True):
                # args.simu_micro_batch_ids["send_backward"] += 1
                # record_name = str(args.simu_rank) + ":cooldown:send_backward:" + str(args.simu_micro_batch_ids["send_backward"])
                # args.simu_stage_operations_trace.append(record_name)
                cmd = CMD(
                    rank_id=args.simu_rank,
                    mg_state=args.simu_state,
                    name_cmd="send_backward",
                    use_cuda=True,
                    stage_operations_trace_dict=args.stage_operations_trace,
                    micro_batch_ids_dict=args.simu_micro_batch_ids,
                    stage_id=args.simu_stage_id,
                    simu_start=args.simu_start,
                    trace_start=args.trace_start,
                    group_kind="pp",
                    input__shape=input__shape,
                    input__dtype=config.pipeline_dtype,
                    current_iter=args.current_iter,
                    args=args
                )
                assert isinstance(input_tensor_grad,list) and len(input_tensor_grad) == 1

                nvtx_add_label_micro_batch_id = str(args.simu_micro_batch_ids["send_backward"])
                with cmd: 
                    nvtx.range_push(f"{args.simu_rank}_co_send_backward_{nvtx_add_label_micro_batch_id}")
                    send_backward(input_tensor_grad, recv_tensor_shapes, config)
                    # args.simu_micro_batch_ids["send_backward"] += 1 if not parallel_state.is_pipeline_first_stage else 0
                    nvtx.range_pop()
        
        # 已完成所有micro-batches的处理
        # Launch any remaining grad reductions.
        if no_sync_context is not None:
            nvtx.range_push(f"{args.simu_rank}_launch_ramianing_grad_sync_func")
            enable_grad_sync()
            if config.grad_sync_func is not None:
                config.grad_sync_func(model.parameters())
            nvtx.range_pop()
    ''' ------------------------------------------- cooldown state -----------------------------------------'''
    args.simu_state = "finalize"
    if config.timers is not None:
        config.timers('forward-backward').stop()

    if config.finalize_model_grads_func is not None and not forward_only:
        # Finalize model grads (perform full grad all-reduce / reduce-scatter for
        # data parallelism, layernorm all-reduce for sequence parallelism, and
        # embedding all-reduce for pipeline parallelism).

        # TODO: 加入非overlap-reudce的 allreduce. overlap情况这里是否要主动生成分桶信息？
        # if not args.overlap_grad_reduce:
        #     # grad allreduce
        #     # args.simu_micro_batch_ids["dp_allreduce"] += 1
        #     # record_name = str(args.simu_rank) + ":finalize:dp_allreduce:" + str(args.simu_micro_batch_ids["dp_allreduce"])
        #     # args.simu_stage_operations_trace.append(record_name)
        #     cmd = CMD(
        #         rank_id=args.simu_rank,
        #         mg_state=args.simu_state,
        #         name_cmd="dp_allreduce",
        #         use_cuda=True,
        #         stage_operations_trace_dict=args.stage_operations_trace,
        #         micro_batch_ids_dict=args.simu_micro_batch_ids,
        #         stage_id=args.simu_stage_id,
        #         simu_start=args.simu_start
        #     )

        # embedding allreduce
        # args.simu_micro_batch_ids["dp_allreduce"] += 1
        # record_name = str(args.simu_rank) + ":finalize:dp_allreduce:" + str(args.simu_micro_batch_ids["dp_allreduce"])
        # args.simu_stage_operations_trace.append(record_name)

        # in training.py we have config.finalize_model_grads_func = finalize_model_grads
        # so here we call finalize_model_grads([model], args)
        nvtx.range_push(f"{args.simu_rank}_finalize_model_grads_func")
        config.finalize_model_grads_func([model], args)
        nvtx.range_pop()


    return forward_data_store
