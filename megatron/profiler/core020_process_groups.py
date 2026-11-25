"""Build logical process groups through the pinned Megatron Core bootstrap."""

from contextlib import ExitStack, contextmanager
import os
from unittest.mock import patch

import torch.distributed as distributed

from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection


class LogicalProcessGroup(distributed.ProcessGroup):
    """Retain native process-group metadata without constructing a communicator."""

    def __init__(self, global_rank, members, backend, description):
        self.members = tuple(members)
        self.global_rank = global_rank
        self.description = description
        self.backend = backend
        super().__init__(self.members.index(global_rank), len(self.members))

    def name(self):
        return self.backend


@contextmanager
def logical_model_parallel(rank, world_size, tensor_model_parallel_size,
                           pipeline_model_parallel_size, expert_model_parallel_size,
                           get_embedding_ranks=None, get_position_embedding_ranks=None, *,
                           context_parallel_size=1):
    """Expose native logical groups over one initialized physical process.

    Native bootstrap owns membership, aliases, and embedding-stage selection.
    Communication interception and matched remote operands are separate capture
    responsibilities; these groups have no communication backend.
    """
    if not distributed.is_initialized() or distributed.get_world_size() != 1:
        raise ValueError("Logical capture requires an initialized physical singleton")
    if parallel_state.model_parallel_is_initialized():
        raise ValueError("Model parallel groups are already initialized")
    if not 0 <= rank < world_size:
        raise ValueError("Logical rank must belong to the configured world")

    original_rank = distributed.get_rank
    original_size = distributed.get_world_size
    original_members = distributed.get_process_group_ranks
    original_global_rank = distributed.get_global_rank
    original_group_rank = distributed.get_group_rank

    def get_rank(group=None):
        if group is None:
            return rank
        if isinstance(group, LogicalProcessGroup):
            return group.rank()
        return original_rank(group)

    def get_world_size(group=None):
        if group is None:
            return world_size
        if isinstance(group, LogicalProcessGroup):
            return group.size()
        return original_size(group)

    def get_process_group_ranks(group):
        if isinstance(group, LogicalProcessGroup):
            return list(group.members)
        return original_members(group)

    def get_global_rank(group, group_rank):
        if isinstance(group, LogicalProcessGroup):
            return group.members[group_rank]
        return original_global_rank(group, group_rank)

    def get_group_rank(group, global_rank):
        if isinstance(group, LogicalProcessGroup):
            return group.members.index(global_rank)
        return original_group_rank(group, global_rank)

    def create_group(ranks, timeout=None, backend="nccl", pg_options=None,
                     use_local_synchronization=False, group_desc=None):
        if rank not in ranks:
            return distributed.GroupMember.NON_GROUP_MEMBER
        return LogicalProcessGroup(rank, ranks, backend, group_desc)

    with ExitStack() as stack:
        for name, function in (("get_rank", get_rank), ("get_world_size", get_world_size),
                               ("get_process_group_ranks", get_process_group_ranks),
                               ("get_global_rank", get_global_rank),
                               ("get_group_rank", get_group_rank)):
            stack.enter_context(patch.object(distributed, name, function))
        # Torch P2POp canonicalizes peer ranks through C10d module aliases.
        for name, function in (("get_global_rank", get_global_rank),
                               ("get_group_rank", get_group_rank)):
            stack.enter_context(patch.object(distributed.distributed_c10d, name, function))
        # Bootstrap removes this platform value before constructing groups.
        # Logical groups construct no NCCL communicator; restore the inherited environment.
        with patch.dict(os.environ), patch.object(parallel_state, "create_group", create_group):
            try:
                parallel_state.initialize_model_parallel(
                    tensor_model_parallel_size=tensor_model_parallel_size,
                    pipeline_model_parallel_size=pipeline_model_parallel_size,
                    expert_model_parallel_size=expert_model_parallel_size,
                    expert_tensor_parallel_size=tensor_model_parallel_size,
                    context_parallel_size=context_parallel_size,
                    create_gloo_process_groups=False,
                    get_embedding_ranks=get_embedding_ranks,
                    get_position_embedding_ranks=get_position_embedding_ranks,
                )
            except BaseException:
                parallel_state.destroy_model_parallel()
                raise
        try:
            yield ProcessGroupCollection.use_mpu_process_groups()
        finally:
            parallel_state.destroy_model_parallel()
