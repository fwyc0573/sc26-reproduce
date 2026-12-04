"""Context-parallel launch identity and interception primitives.

This module deliberately has no Megatron training imports so CPU replay can
load the CP boundary without importing the native training stack.
"""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
import sys
from unittest.mock import patch
from weakref import WeakKeyDictionary

import torch


class ExchangeParent:
    """One schedule parent. Identify invocations by autograd context, never by call count."""

    def __init__(self, phase, rank, members):
        self.phase, self.rank, self.members = phase, rank, members
        self.invocations = WeakKeyDictionary()
        self.next_index = 0

    def records(self, endpoints, primitive, observe_layout=None):
        phase, rank, members = self.phase, self.rank, self.members
        frame = sys._getframe(1)
        while frame is not None:
            if frame.f_code.co_name == phase:
                ctx = frame.f_locals.get("ctx")
                if isinstance(ctx, torch.autograd.function.FunctionCtx):
                    break
            frame = frame.f_back
        else:
            raise ValueError(f"Cannot identify CP {phase} invocation on rank {rank}")
        if ctx not in self.invocations:
            self.invocations[ctx] = (self.next_index, {"isend": 0, "irecv": 0})
            self.next_index += 1
        invocation, rounds = self.invocations[ctx]
        if observe_layout is not None:
            observe_layout(phase, frame.f_locals)
        del frame
        rows = []
        turns = rounds.copy()
        for direction, tensor, peer in endpoints:
            if direction not in rounds:
                raise ValueError(f"CP rank {rank} {phase} invocation {invocation}: unknown endpoint {direction}")
            if type(peer) is not int or peer not in members or peer == rank:
                raise ValueError(f"CP rank {rank} {phase} invocation {invocation} round {turns[direction]}: unknown {direction} peer {peer}")
            src, dst = (rank, peer) if direction == "isend" else (peer, rank)
            rows.append((direction, {"group": "cp", "comm_func": direction, "primitive": primitive,
                "pass": phase, "invocation": invocation, "round": turns[direction],
                "group_ranks": members, "source_rank": src, "destination_rank": dst,
                "input__shape": list(tensor.shape), "input__dtype": str(tensor.dtype),
                "payload_bytes": tensor.numel() * tensor.element_size()}))
            turns[direction] += 1
        rounds.update(turns)
        return rows


@contextmanager
def intercept_cp(group, active, launch):
    """Intercept a whole batch once; preserve c10d's identity-based internal dispatch."""
    dist = torch.distributed
    rank, members = dist.get_rank(), dist.get_process_group_ranks(group)
    def direct(function, bind_peer):
        @wraps(function)
        def communicate(*args, **kwargs):
            # The batch primitive dispatches its own component operations. Its
            # outer call owns their interval, including the native coalescing exit.
            if in_batch.get() or not active(kwargs.get("group", args[2] if len(args) > 2 else None)):
                return function(*args, **kwargs)
            tensor, peer, group_peer = bind_peer(*args, **kwargs)
            if group_peer is not None:
                if peer is not None or type(group_peer) is not int or group_peer not in range(len(members)):
                    raise ValueError(f"CP rank {rank} {function.__name__}: invalid peers {peer=}, {group_peer=}")
                peer = members[group_peer]
            return launch(lambda: function(*args, **kwargs),
                          [(function.__name__, tensor, peer)], function.__name__)
        return communicate

    batch = dist.batch_isend_irecv
    in_batch = ContextVar("cp_batch", default=False)

    @wraps(batch)
    def batched(p2p_op_list):
        if not p2p_op_list or not any(active(op.group) for op in p2p_op_list):
            return batch(p2p_op_list)
        endpoints = []
        for op in p2p_op_list:
            if op.group is not group:
                raise ValueError(f"CP rank {rank} batch has conflicting groups for {op.op.__name__} peer {op.peer}")
            endpoints.append((op.op.__name__, op.tensor, op.peer))
        token = in_batch.set(True)
        try:
            return launch(lambda: batch(p2p_op_list), endpoints, batch.__name__)
        finally:
            in_batch.reset(token)

    def send_peer(tensor, dst=None, group=None, tag=0, group_dst=None):
        return tensor, dst, group_dst

    def recv_peer(tensor, src=None, group=None, tag=0, group_src=None):
        return tensor, src, group_src

    with ExitStack() as stack:
        for name, wrapper in (("isend", direct(dist.isend, send_peer)),
                              ("irecv", direct(dist.irecv, recv_peer)), ("batch_isend_irecv", batched)):
            # P2POp validates function identity against the c10d aliases.
            for module in (dist, dist.distributed_c10d):
                stack.enter_context(patch.object(module, name, wrapper))
        yield
