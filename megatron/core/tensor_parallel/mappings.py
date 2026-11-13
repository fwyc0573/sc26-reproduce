# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

import torch

from megatron.core.parallel_state import (
    get_expert_model_parallel_group,
    get_tensor_and_expert_parallel_group,
    get_tensor_model_parallel_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)

from .utils import split_tensor_along_last_dim
import torch.cuda.nvtx as nvtx

from megatron.profiler.cmd import CMD, current_cmd_var


def _get_sequence_parallel_world_size_and_rank():
    """Resolve sequence-parallel partitioning for physical or fake ranks."""
    world_size = get_tensor_model_parallel_world_size()
    rank = get_tensor_model_parallel_rank()

    # Scaling Mode executes one fake rank in a physical world of one. The
    # fake rank still owns one sequence partition, so use its fake TP size and
    # rank for local slicing. During ordinary unit construction there may be
    # no global training arguments yet; the physical process group is then the
    # only available parallel context.
    try:
        from megatron.training import get_args

        args = get_args()
    except (AssertionError, RuntimeError):
        args = None

    if args is not None and getattr(args, "is_scaling_mode", False):
        fake_tp = int(getattr(args, "fake_tp", 0))
        fake_rank = int(getattr(args, "tp_rank", 0))
        if fake_tp <= 0:
            raise ValueError(f"Scaling Mode requires fake_tp > 0, got {fake_tp}")
        if fake_rank < 0 or fake_rank >= fake_tp:
            raise ValueError(
                f"Scaling Mode fake TP rank {fake_rank} is outside [0, {fake_tp})"
            )
        return fake_tp, fake_rank

    return world_size, rank


def _get_tensor_parallel_world_size_and_rank():
    """Resolve tensor-parallel partitioning for physical or fake ranks."""
    world_size = get_tensor_model_parallel_world_size()
    rank = get_tensor_model_parallel_rank()

    try:
        from megatron.training import get_args

        args = get_args()
    except (AssertionError, RuntimeError):
        args = None

    if args is not None and getattr(args, "is_scaling_mode", False):
        fake_tp = int(getattr(args, "fake_tp", 0))
        fake_rank = int(getattr(args, "tp_rank", 0))
        if fake_tp <= 0:
            raise ValueError(f"Scaling Mode requires fake_tp > 0, got {fake_tp}")
        if fake_rank < 0 or fake_rank >= fake_tp:
            raise ValueError(
                f"Scaling Mode fake TP rank {fake_rank} is outside [0, {fake_tp})"
            )
        return fake_tp, fake_rank

    return world_size, rank

# @CMD.get_trace_decorator(attrs={'input_': ['shape', 'dtype'], 'func': ['name']}, group_type='tp', comm_func='allreduce')
def _reduce(input_, func=None, op=torch.distributed.ReduceOp.SUM, async_op=False):
    """All-reduce the input tensor across model parallel group."""

    # Bypass the function if we are using only 1 GPU (both in scaling or realistic mode).
    try:
        from megatron.training import get_args

        args = get_args()
    except (AssertionError, RuntimeError):
        args = None

    if args is not None and getattr(args, "is_scaling_mode", False):
        tp_size = int(args.fake_tp)
        if tp_size <= 0:
            raise ValueError(f"Scaling Mode requires fake_tp > 0, got {tp_size}")
    else:
        tp_size = get_tensor_model_parallel_world_size()

    if tp_size == 1:
        return input_

    group = get_tensor_model_parallel_group()
    from megatron.profiler import reduce_wrapper
    input_ = reduce_wrapper(input_, func=func, op=op, async_op=async_op, tp_group=group)

    return input_

def _split_along_last_dim(input_):
    """Split the tensor along its last dimension and keep the
    corresponding slice."""

    world_size, rank = _get_tensor_parallel_world_size_and_rank()
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    # Split along last dimension.
    input_list = split_tensor_along_last_dim(input_, world_size)

    # Note: torch.split does not create contiguous tensors by default.
    output = input_list[rank].contiguous()

    return output


def _split_along_first_dim(input_):
    """Split the tensor along its first dimension and keep the
    corresponding slice."""

    world_size, rank = _get_sequence_parallel_world_size_and_rank()
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    # Split along first dimension.
    dim_size = input_.size()[0]
    assert (
        dim_size % world_size == 0
    ), "First dimension of the tensor should be divisible by tensor parallel size"
    local_dim_size = dim_size // world_size
    dim_offset = rank * local_dim_size

    output = input_[dim_offset : dim_offset + local_dim_size].contiguous()

    return output

@CMD.get_trace_decorator(attrs={'input_': ['shape', 'dtype'], 'func': ['name']}, group_type='tp', comm_func='allgather')
def _gather_along_last_dim(input_):
    """Gather tensors and concatinate along the last dimension."""

    world_size, rank = _get_tensor_parallel_world_size_and_rank()
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    try:
        from megatron.training import get_args

        args = get_args()
    except (AssertionError, RuntimeError):
        args = None

    if args is not None and getattr(args, "is_scaling_mode", False):
        output_parts = [
            input_.new_zeros(tuple(input_.shape[:-1]) + (input_.shape[-1],))
            for _ in range(world_size)
        ]
        output_parts[rank] = input_
        return torch.cat(output_parts, dim=-1).contiguous()

    # Size and dimension.
    last_dim = input_.dim() - 1

    tensor_list = [torch.empty_like(input_) for _ in range(world_size)]
    tensor_list[rank] = input_
    torch.distributed.all_gather(tensor_list, input_, group=get_tensor_model_parallel_group())

    # Note: torch.cat already creates a contiguous tensor.
    output = torch.cat(tensor_list, dim=last_dim).contiguous()

    return output


def _reduce_scatter_along_last_dim(input_, func=None):
    """Reduce-scatter tensors on the last dimension."""
    num_dims = input_.dim()
    permute_order = (num_dims - 1,) + tuple(range(num_dims - 1))
    input_ = input_.permute(permute_order).contiguous()

    output = _reduce_scatter_along_first_dim(input_)

    permute_order = tuple(range(1, num_dims)) + (0,)
    output = output.permute(permute_order).contiguous()

    return output


@CMD.get_trace_decorator(attrs={"input_": ["shape", "dtype"]}, group_type="tp", comm_func="allgather")
def _gather_along_first_dim(input_):
    """Gather tensors and concatinate along the first dimension."""

    world_size, rank = _get_sequence_parallel_world_size_and_rank()
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    dim_size = list(input_.size())
    dim_size[0] = dim_size[0] * world_size

    try:
        from megatron.training import get_args

        args = get_args()
    except (AssertionError, RuntimeError):
        args = None
    if args is not None and getattr(args, "is_scaling_mode", False):
        local_dim_size = input_.size(0)
        output_parts = [input_.new_zeros((local_dim_size,) + tuple(input_.shape[1:])) for _ in range(world_size)]
        output_parts[rank] = input_
        return torch.cat(output_parts, dim=0).contiguous()

    output = torch.empty(dim_size, dtype=input_.dtype, device=torch.cuda.current_device())
    torch.distributed._all_gather_base(
        output, input_.contiguous(), group=get_tensor_model_parallel_group()
    )

    return output

@CMD.get_trace_decorator(attrs={'input_': ['shape', 'dtype'], 'func': ['name']}, group_type='tp', comm_func='reduce_scatter')
def _reduce_scatter_along_first_dim(input_, func=None):
    """Reduce-scatter the input tensor across model parallel group."""
    world_size, rank = _get_sequence_parallel_world_size_and_rank()
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    dim_size = list(input_.size())
    assert (
        dim_size[0] % world_size == 0
    ), "First dimension of the tensor should be divisible by tensor parallel size"

    try:
        from megatron.training import get_args

        args = get_args()
    except (AssertionError, RuntimeError):
        args = None
    if args is not None and getattr(args, "is_scaling_mode", False):
        local_dim_size = input_.size(0) // world_size
        dim_offset = rank * local_dim_size
        return input_[dim_offset : dim_offset + local_dim_size].contiguous()

    dim_size[0] = dim_size[0] // world_size

    output = torch.empty(dim_size, dtype=input_.dtype, device=torch.cuda.current_device())
    torch.distributed._reduce_scatter_base(
        output, input_.contiguous(), group=get_tensor_model_parallel_group()
    )
    return output


def _gather_along_first_dim_moe(input_):
    """Gather tensors and concatenate along the first dimension."""
    group = get_tensor_and_expert_parallel_group()
    world_size = torch.distributed.get_world_size(group=group)
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    dim_size = list(input_.size())
    dim_size[0] = dim_size[0] * world_size

    output = torch.empty(dim_size, dtype=input_.dtype, device=torch.cuda.current_device())
    torch.distributed._all_gather_base(output, input_.contiguous(), group=group)

    return output


def _reduce_scatter_along_first_dim_moe(input_):
    """Reduce-scatter the input tensor across model parallel group."""
    group = get_tensor_and_expert_parallel_group()
    world_size = torch.distributed.get_world_size(group=group)
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    dim_size = list(input_.size())
    assert dim_size[0] % world_size == 0
    dim_size[0] = dim_size[0] // world_size

    output = torch.empty(dim_size, dtype=input_.dtype, device=torch.cuda.current_device())
    torch.distributed._reduce_scatter_base(output, input_.contiguous(), group=group)
    return output


@CMD.get_trace_decorator(attrs={'input_': ['shape', 'dtype'], 'func': ['name']}, group_type='exp', comm_func='allgather')
def _gather_along_first_dim_expert_parallel(input_, func=None):
    """Gather tensors and concatenate along the first dimension."""
    group = get_expert_model_parallel_group()
    world_size = torch.distributed.get_world_size(group=group)
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    dim_size = list(input_.size())
    dim_size[0] = dim_size[0] * world_size

    output = torch.empty(dim_size, dtype=input_.dtype, device=torch.cuda.current_device())
    torch.distributed._all_gather_base(output, input_.contiguous(), group=group)

    return output


class _CopyToModelParallelRegion(torch.autograd.Function):
    """Pass the input to the model parallel region."""

    @staticmethod
    def symbolic(graph, input_):
        return input_

    @staticmethod
    def forward(ctx, input_):
        nvtx.range_push("column_f_fwd")
        back_input_ = input_
        nvtx.range_pop()
        return back_input_

    @staticmethod
    def backward(ctx, grad_output):
        nvtx.range_push("column_f_bwd")
        reduce_result = _reduce(grad_output)
        nvtx.range_pop()
        return reduce_result

class _ReduceFromModelParallelRegion(torch.autograd.Function):
    """All-reduce the input from the model parallel region."""

    @staticmethod
    def symbolic(graph, input_):
        return _reduce(input_)

    @staticmethod
    def forward(ctx, input_, func='embedding_fwd'):
        nvtx.range_push("row_g_fwd")
        try:
            if get_tensor_model_parallel_world_size() == 1:
                return input_
            # "embedding_fwd"
            return _reduce(input_, func=func)
        finally:
            nvtx.range_pop()

    @staticmethod
    def backward(ctx, grad_output):
        nvtx.range_push("row_g_bwd")
        back_grad_output = grad_output
        nvtx.range_pop()
        return back_grad_output


class _ScatterToModelParallelRegion(torch.autograd.Function):
    """Split the input and keep only the corresponding chuck to the rank."""

    @staticmethod
    def symbolic(graph, input_):
        return _split_along_last_dim(input_)

    @staticmethod
    def forward(ctx, input_):
        nvtx.range_push("row_f_fwd")
        split_result = _split_along_last_dim(input_)
        nvtx.range_pop()
        return split_result

    @staticmethod
    def backward(ctx, grad_output):
        nvtx.range_push("row_f_bwd")
        gather_result = _gather_along_last_dim(grad_output)
        nvtx.range_pop()
        return gather_result


class _GatherFromModelParallelRegion(torch.autograd.Function):
    """Gather the input from model parallel region and concatinate."""

    @staticmethod
    def symbolic(graph, input_):
        return _gather_along_last_dim(input_)

    @staticmethod
    def forward(ctx, input_):
        nvtx.range_push("column_g_fwd")
        gather_result = _gather_along_last_dim(input_)
        nvtx.range_pop()
        return gather_result

    @staticmethod
    def backward(ctx, grad_output):
        nvtx.range_push("column_g_bwd")
        split_result = _split_along_last_dim(grad_output)
        nvtx.range_pop()
        return split_result


class _ScatterToSequenceParallelRegion(torch.autograd.Function):
    """Split the input and keep only the corresponding chuck to the rank."""

    @staticmethod
    def symbolic(graph, input_):
        return _split_along_first_dim(input_)

    @staticmethod
    def forward(ctx, input_):
        return _split_along_first_dim(input_)

    @staticmethod
    def backward(ctx, grad_output):
        return _gather_along_first_dim(grad_output)


class _GatherFromSequenceParallelRegion(torch.autograd.Function):
    """Gather the input from sequence parallel region and concatinate."""

    @staticmethod
    def symbolic(graph, input_, tensor_parallel_output_grad=True):
        return _gather_along_first_dim(input_)

    @staticmethod
    def forward(ctx, input_, tensor_parallel_output_grad=True):
        ctx.tensor_parallel_output_grad = tensor_parallel_output_grad
        return _gather_along_first_dim(input_)

    @staticmethod
    def backward(ctx, grad_output):
        tensor_parallel_output_grad = ctx.tensor_parallel_output_grad

        # If the computation graph after the gather operation is
        # in the tensor parallel mode, output gradients need to reduce
        # scattered and whereas if the computation is duplicated,
        # output gradients need to be scattered.
        if tensor_parallel_output_grad:
            return _reduce_scatter_along_first_dim(grad_output), None
        else:
            return _split_along_first_dim(grad_output), None


class _ReduceScatterToSequenceParallelRegion(torch.autograd.Function):
    """Reduce scatter the input from the model parallel region."""

    @staticmethod
    def symbolic(graph, input_):
        return _reduce_scatter_along_first_dim(input_)

    @staticmethod
    def forward(ctx, input_):
        return _reduce_scatter_along_first_dim(input_)

    @staticmethod
    def backward(ctx, grad_output):
        return _gather_along_first_dim(grad_output)


class _GatherFromSequenceParallelRegionToMOE(torch.autograd.Function):
    """Gather the input from model parallel region and concatenate."""  # TODO

    @staticmethod
    def symbolic(graph, input_):
        return _gather_along_first_dim_moe(input_)

    @staticmethod
    def forward(ctx, input_):
        return _gather_along_first_dim_moe(input_,)

    @staticmethod
    def backward(ctx, grad_output):
        return _reduce_scatter_along_first_dim_moe(grad_output)


class _ReduceScatterToSequenceParallelRegionFromMOE(torch.autograd.Function):
    """Reduce scatter the input from the model parallel region."""

    @staticmethod
    def symbolic(graph, input_):
        return _reduce_scatter_along_first_dim_moe(input_)

    @staticmethod
    def forward(ctx, input_):
        return _reduce_scatter_along_first_dim_moe(input_,)

    @staticmethod
    def backward(ctx, grad_output):
        return _gather_along_first_dim_moe(grad_output)


class _AllGatherFromTensorParallelRegion(torch.autograd.Function):
    """Gather the input from model parallel region and concatenate."""

    @staticmethod
    def symbolic(graph, input_):
        return _gather_along_last_dim(input_)

    @staticmethod
    def forward(ctx, input_):
        return _gather_along_last_dim(input_,)

    @staticmethod
    def backward(ctx, grad_output):
        return _reduce_scatter_along_last_dim(grad_output)


class _ReduceScatterToTensorParallelRegion(torch.autograd.Function):
    """Reduce scatter the input from the model parallel region."""

    @staticmethod
    def symbolic(graph, input_):
        return _reduce_scatter_along_last_dim(input_)

    @staticmethod
    def forward(ctx, input_, func=None):
        return _reduce_scatter_along_last_dim(input_, func=func)

    @staticmethod
    def backward(ctx, grad_output):
        return _gather_along_last_dim(grad_output)


# class _AllToAll(torch.autograd.Function):
#     @staticmethod
#     def forward(ctx, group, input, output_split_sizes, input_split_sizes):
#         ctx.group = group
#         ctx.output_split_sizes = output_split_sizes
#         ctx.input_split_sizes = input_split_sizes

#         world_size = torch.distributed.get_world_size(group=group)
#         # Bypass the function if we are using only 1 GPU.
#         if world_size == 1:
#             return input

#         input = input.contiguous()
#         if output_split_sizes is None:
#             # Equal split (all2all)
#             output = torch.empty_like(input)
#         else:
#             # Unequal split (all2all-v)
#             output = input.new_empty(
#                 size=[sum(output_split_sizes)] + list(input.size()[1:]),
#                 dtype=input.dtype,
#                 device=torch.cuda.current_device(),
#             )
#         torch.distributed.all_to_all_single(
#             output,
#             input,
#             output_split_sizes=output_split_sizes,
#             input_split_sizes=input_split_sizes,
#             group=group,
#         )
#         return output

#     @staticmethod
#     def backward(ctx, *grad_output):
#         return (
#             None,
#             _AllToAll.apply(ctx.group, *grad_output, ctx.input_split_sizes, ctx.output_split_sizes),
#             None,
#             None,
#         )

@CMD.get_trace_decorator(
    attrs={'input_': ['shape', 'dtype']},
    comm_func='all_to_all',
    dynamic_attrs={'group': 'group_type'}
)
def _profiled_all_to_all_single(input_, output_split_sizes, input_split_sizes, group, group_type, is_scaling_mode=False):
    """Record an all-to-all and preserve available fake self contributions."""
    if is_scaling_mode:
        if group_type == "tp":
            world_size, rank = _get_tensor_parallel_world_size_and_rank()
        elif group_type == "exp":
            from megatron.training import get_args

            args = get_args()
            world_size, rank = args.fake_exp, args.exp_rank
        else:
            raise ValueError(f"Fake all-to-all requires a TP or expert group, got {group_type}")
        if world_size == 1:
            return input_

        if output_split_sizes is None:
            input_rows = output_rows = input_.size(0) // world_size
            input_offset = output_offset = rank * input_rows
            total_output_rows = input_.size(0)
        else:
            input_rows = int(input_split_sizes[rank])
            output_rows = int(output_split_sizes[rank])
            input_offset = int(sum(input_split_sizes[:rank]))
            output_offset = int(sum(output_split_sizes[:rank]))
            total_output_rows = int(sum(output_split_sizes))
        if input_rows != output_rows:
            raise ValueError("All-to-all self send and receive counts must match")

        # The self exchange is known even when peer operands are unavailable.
        # Keep its native sender/receiver position inside the communication range.
        output = input_.new_zeros([total_output_rows] + list(input_.size()[1:]))
        output.narrow(0, output_offset, output_rows).copy_(
            input_.narrow(0, input_offset, input_rows)
        )
        return output

    # Keep pre-comm tensor materialization inside the profiled comm wrapper so
    # these kernels are attributed to comm phase in kernel-ground-truth mode.
    input_ = input_.contiguous()

    if output_split_sizes is None:
        output = torch.empty_like(input_)
    else:
        output = input_.new_empty(
            size=[sum(output_split_sizes)] + list(input_.size()[1:]),
            dtype=input_.dtype,
            device=torch.cuda.current_device(),
        )
    
    torch.distributed.all_to_all_single(
        output,
        input_,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
    )
    return output


def _emulate_comm_adjacent_copies(tensor: torch.Tensor, copy_iters: int) -> torch.Tensor:
    """Materialize deterministic copy kernels to emulate comm-adjacent data movement."""
    if copy_iters < 0:
        raise ValueError(f"copy_iters must be >= 0, got {copy_iters}")
    out = tensor
    for _ in range(copy_iters):
        tmp = torch.empty_like(out)
        tmp.copy_(out)
        out = tmp
    return out


class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        group,
        input,
        output_split_sizes,
        input_split_sizes,
        group_type_for_profiling,
        is_scaling_mode,
        scaling_comm_adjacent_copy_iters,
    ):
        ctx.group = group
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        ctx.group_type_for_profiling = group_type_for_profiling
        ctx.is_scaling_mode = is_scaling_mode
        ctx.scaling_comm_adjacent_copy_iters = scaling_comm_adjacent_copy_iters

        # ctx.current_cmd_for_backward = current_cmd

        # original_cmd = CMD.get_current_cmd()
        # CMD.set_current_cmd(current_cmd)


        world_size = torch.distributed.get_world_size(group=group)
        # Bypass the function if we are using only 1 GPU.
        # if world_size == 1:
        #     return input

        output = _profiled_all_to_all_single(
            input,
            output_split_sizes,
            input_split_sizes,
            group,
            group_type_for_profiling,
            is_scaling_mode
        )

        # CMD.set_current_cmd(original_cmd)
        return output

    @staticmethod
    def backward(ctx, *grad_output):
        grad_input = grad_output[0]
        if ctx.is_scaling_mode and ctx.scaling_comm_adjacent_copy_iters > 0:
            grad_input = _emulate_comm_adjacent_copies(
                grad_input, ctx.scaling_comm_adjacent_copy_iters
            )
        return (
            None,
            _AllToAll.apply(
                ctx.group,
                grad_input,
                ctx.input_split_sizes,
                ctx.output_split_sizes,
                ctx.group_type_for_profiling,
                ctx.is_scaling_mode,
                ctx.scaling_comm_adjacent_copy_iters,
            ),
            None,
            None,
            None,
            None, # for is_scaling_mode
            None, # for scaling_comm_adjacent_copy_iters
        )

    # @staticmethod
    # def backward(ctx, *grad_output):
    #     current_cmd = ctx.current_cmd_for_backward
    #     original_cmd = CMD.get_current_cmd()
    #     CMD.set_current_cmd(current_cmd)

    #     backward_result = _AllToAll.apply(
    #         ctx.group, 
    #         *grad_output, 
    #         ctx.input_split_sizes, 
    #         ctx.output_split_sizes, 
    #         ctx.group_type_for_profiling, 
    #         ctx.is_scaling_mode,
    #         current_cmd
    #     )

    #     CMD.set_current_cmd(original_cmd)

    #     return (
    #         None,
    #         backward_result,
    #         None,
    #         None,
    #         None,
    #         None, # for is_scaling_mode
    #         None, # for current_cmd
    #     )




# -----------------
# Helper functions.
# -----------------


def copy_to_tensor_model_parallel_region(input_):
    return _CopyToModelParallelRegion.apply(input_)


def reduce_from_tensor_model_parallel_region(input_):
    return _ReduceFromModelParallelRegion.apply(input_)


def scatter_to_tensor_model_parallel_region(input_):
    return _ScatterToModelParallelRegion.apply(input_)


def gather_from_tensor_model_parallel_region(input_):
    return _GatherFromModelParallelRegion.apply(input_)


def scatter_to_sequence_parallel_region(input_):
    return _ScatterToSequenceParallelRegion.apply(input_)


def gather_from_sequence_parallel_region(input_, tensor_parallel_output_grad=True):
    return _GatherFromSequenceParallelRegion.apply(input_, tensor_parallel_output_grad)


def reduce_scatter_to_sequence_parallel_region(input_):
    return _ReduceScatterToSequenceParallelRegion.apply(input_)


@CMD.get_trace_decorator(
    attrs={"input_": ["shape", "dtype"]},
    group_type="exp",
    comm_func="allgather",
)
def gather_from_sequence_parallel_region_to_moe(input_, use_global_buffer=False):
    del use_global_buffer
    return _GatherFromSequenceParallelRegionToMOE.apply(input_)


@CMD.get_trace_decorator(
    attrs={"input_": ["shape", "dtype"]},
    group_type="exp",
    comm_func="reduce_scatter",
)
def reduce_scatter_to_sequence_parallel_region_from_moe(input_):
    return _ReduceScatterToSequenceParallelRegionFromMOE.apply(input_)

# @CMD.get_trace_decorator(attrs={'input_': ['shape', 'dtype'], 'func': ['name']}, group_type='tp', comm_func='allgather')
def all_gather_last_dim_from_tensor_parallel_region(input_, func=None):
    return _AllGatherFromTensorParallelRegion.apply(input_)

def reduce_scatter_last_dim_to_tensor_parallel_region(input_, func=None):
    return _ReduceScatterToTensorParallelRegion.apply(input_)


@CMD.get_trace_decorator(attrs={'input_': ['shape', 'dtype'], 'func': ['name']}, group_type='exp', comm_func='alltoall')
def _all_to_all_exp_wrapper(group, input_, output_split_sizes_=None, input_split_sizes_=None, func=None):
    return _AllToAll.apply(group, input_, output_split_sizes_, input_split_sizes_, "exp", False, 0)

@CMD.get_trace_decorator(attrs={'input_': ['shape', 'dtype'], 'func': ['name']}, group_type='tp', comm_func='alltoall')
def _all_to_all_tp_wrapper(group, input_, output_split_sizes_=None, input_split_sizes_=None, func=None):
    return _AllToAll.apply(group, input_, output_split_sizes_, input_split_sizes_, "tp", False, 0)

# # No need to use this function, use _all_to_all_exp_wrapper and _all_to_all_tp_wrapper 
# # instead (we do this because we find that comm. op calls are different in this func)
# def all_to_all(group, input_, output_split_sizes_=None, input_split_sizes_=None, func=None, group_type=None):
#     if group_type == "exp":
#         return _all_to_all_exp_wrapper(group, input_, output_split_sizes_, input_split_sizes_, func)
#     elif group_type == "tp":
#         return _all_to_all_tp_wrapper(group, input_, output_split_sizes_, input_split_sizes_, func)
#     else:
#         return _AllToAll.apply(group, input_, output_split_sizes_, input_split_sizes_)




def all_to_all(group, input_, output_split_sizes_=None, input_split_sizes_=None, func=None, group_type=None):
    """
    The main entry point for all_to_all communication.
    It passes the group_type to the autograd function for profiling.
    """
    from megatron.training import get_args
    args = get_args()
    is_scaling_mode = getattr(args, 'is_scaling_mode', False)
    scaling_comm_adjacent_copy_iters = int(
        getattr(args, 'scaling_comm_adjacent_copy_iters', 0)
    )
    if scaling_comm_adjacent_copy_iters < 0:
        raise ValueError(
            "--scaling-comm-adjacent-copy-iters must be >= 0, got "
            f"{scaling_comm_adjacent_copy_iters}"
        )
    # current_cmd = CMD.get_current_cmd()
    return _AllToAll.apply(
        group,
        input_,
        output_split_sizes_,
        input_split_sizes_,
        group_type,
        is_scaling_mode,
        scaling_comm_adjacent_copy_iters,
    )




def all_to_all_sp2hp(input_, func=None):
    world_size, _ = _get_tensor_parallel_world_size_and_rank()
    tp_group = get_tensor_model_parallel_group()
    input_ = input_.reshape(-1, input_.shape[-1])
    split_tensors = torch.split(
        input_, split_size_or_sections=input_.shape[-1] // world_size, dim=1
    )
    concat_tensor = torch.cat(split_tensors, dim=0)
    output = all_to_all(tp_group, concat_tensor, func=func, group_type="tp")
    return output

def all_to_all_hp2sp(input_, func=None):
    world_size, _ = _get_tensor_parallel_world_size_and_rank()
    input_ = input_.reshape(-1, input_.shape[-1])
    tp_group = get_tensor_model_parallel_group()
    input_exchanged = all_to_all(tp_group, input_, func=func, group_type="tp")
    input_reshaped = input_exchanged.reshape(-1, input_exchanged.shape[-1])
    split_tensors = torch.split(
        input_reshaped, split_size_or_sections=input_reshaped.shape[0] // world_size, dim=0
    )
    output = torch.cat(split_tensors, dim=-1)
    return output
