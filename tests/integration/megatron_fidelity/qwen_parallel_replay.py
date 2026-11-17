"""Reconstruct qualified TP2/EP2 results after checking the current local send."""

from collections import Counter
from contextlib import contextmanager, ExitStack
from functools import wraps
import hashlib
import json
from pathlib import Path

from audit_old_dense_work import tensor_identity
from parallel_collective_replay import assemble_collective


class ParallelCollectiveReplay:
    """Consume qualified native boundaries by group and use only peer sends."""

    def __init__(self, directory, rank, step, readiness):
        self.directory = Path(directory).resolve()
        self.rank = rank
        self.step = step
        self.counts = Counter()
        self.results = []
        ready = json.loads(Path(readiness).read_text())
        if (not ready["passed"] or not ready["execution_completed"]
                or Path(ready["native_directory"]).resolve() != self.directory
                or rank not in ready["ranks"] or step not in range(ready["steps"])):
            raise ValueError("Parallel replay requires qualified native operands for this rank and step")
        if hashlib.sha256(Path(ready["native_work_report"]).read_bytes()).hexdigest() != ready["native_work_sha256"]:
            raise ValueError("Native work report changed after parallel operand qualification")
        for name, expected in ready["source_sha256"].items():
            if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != expected:
                raise ValueError("Qualified parallel reconstruction source changed: " + name)
        self.manifests = {}
        self.indexes = {}
        for peer in ready["ranks"]:
            path = self.directory / f"rank{peer}" / f"step{step}" / "collectives.json"
            manifest = json.loads(path.read_text())
            if not manifest["completed"] or manifest["rank"] != peer or manifest["step"] != step:
                raise ValueError("Native parallel manifest is incomplete or belongs to another rank step")
            counts = Counter()
            index = {}
            for ordinal, record in enumerate(manifest["records"]):
                group = tuple(record["members"])
                if (record["rank"] != peer or record["step"] != step or record["ordinal"] != ordinal
                        or (len(group) != 2 and not (len(group) == 4 and record["kind"] == "all_gather"))
                        or peer not in group or record["group_ordinal"] != counts[group]):
                    raise ValueError("Native parallel rank, group or boundary order changed")
                index[(group, record["group_ordinal"])] = record
                counts[group] += 1
            checked = [row for row in ready["checks"] if row["rank"] == peer and row["step"] == step]
            if (len(checked) != len(index) or not index or any(not row["input_only_output_exact"] for row in checked)
                    or {(tuple(row["members"]), row["group_ordinal"], row["ordinal"], row["kind"])
                        for row in checked} != {(key[0], key[1], row["ordinal"], row["kind"])
                        for key, row in index.items()}):
                raise ValueError("CPU qualification does not cover every native parallel boundary")
            self.manifests[peer] = manifest
            self.indexes[peer] = index

    def reconstruct(self, kind, input_, members, *, op="SUM", input_splits=None, output_splits=None):
        import torch

        group = tuple(members)
        key = (group, self.counts[group])
        if key not in self.indexes[self.rank]:
            raise ValueError("Fake issued an unqualified or repeated parallel boundary")
        record = self.indexes[self.rank][key]
        if record["kind"] != kind or record["op"] != op:
            raise ValueError("Fake parallel operation or per-group order differs from native")
        if kind == "all_to_all":
            sent = list(input_splits) if input_splits is not None else [input_.size(0) // len(group)] * len(group)
            received = list(output_splits) if output_splits is not None else [input_.size(0) // len(group)] * len(group)
            if sent != record["input_splits"] or received != record["output_splits"]:
                raise ValueError("Fake all-to-all splits differ from native")
        if kind == "reduce_scatter":
            sent = list(input_splits) if input_splits is not None else [input_.size(0) // len(group)] * len(group)
            expected = record.get("input_splits", [input_.size(0) // len(group)] * len(group))
            if sent != expected:
                raise ValueError("Fake reduce-scatter splits differ from native")
        peers = {peer: self.indexes[peer][key] for peer in group}
        if kind == "all_gather" and output_splits is not None:
            if list(output_splits) != [peer["input_identity"]["shape"][0] for peer in peers.values()]:
                raise ValueError("Fake all-gather splits differ from native")
        inputs = {}
        local = input_.detach().cpu()
        for peer, metadata in peers.items():
            if any(metadata[field] != record[field] for field in ("step", "members", "group_ordinal", "kind", "op")):
                raise ValueError("Native peer parallel metadata differs from the current boundary")
            path = self.directory / f"rank{peer}" / f"step{self.step}" / f"collective{metadata['ordinal']}.pt"
            stat = path.stat()
            if stat.st_size != metadata["bytes"] or stat.st_mtime_ns != metadata["mtime_ns"]:
                raise ValueError("Native parallel operand file changed after qualification")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if (any(payload[field] != metadata[field]
                    for field in ("rank", "step", "members", "ordinal", "group_ordinal", "kind", "op"))
                    or tensor_identity(payload["input"]) != metadata["input_identity"]):
                raise ValueError("Native parallel send changed after qualification")
            if kind == "all_to_all" and any(payload[field] != metadata[field]
                    for field in ("input_splits", "output_splits")):
                raise ValueError("Native all-to-all splits changed after qualification")
            if kind == "reduce_scatter" and payload.get("input_splits") != metadata.get("input_splits"):
                raise ValueError("Native reduce-scatter splits changed after qualification")
            if peer == self.rank:
                if local.dtype != payload["input"].dtype or not torch.equal(local, payload["input"]):
                    raise ValueError("Fake local parallel send differs from native; replay refused")
                inputs[peer] = local
            else:
                inputs[peer] = payload["input"]
        output = assemble_collective(record, inputs, peers)
        if tensor_identity(output) != record["output_identity"]:
            raise ValueError("Current local plus native peer sends do not reconstruct the native result")
        self.results.append({"rank": self.rank, "step": self.step, "ordinal": record["ordinal"],
            "group_ordinal": record["group_ordinal"], "members": list(group), "kind": kind,
            "local_input_exact": True, "input_only_output_exact": True})
        self.counts[group] += 1
        return output.to(device=input_.device)

    def finish(self):
        if len(self.results) != len(self.indexes[self.rank]):
            raise ValueError("Fake did not consume every qualified native parallel boundary")
        return self.results


@contextmanager
def replay_parallel_mappings(active, groups, replay_range):
    """Connect fake TP/EP call sites to strict replay before constructing the model."""
    from unittest.mock import patch

    import torch
    from megatron.core.tensor_parallel import layers, mappings
    from megatron.core.transformer.moe import token_dispatcher
    import megatron.profiler as profiler

    def replay_output(output, kind, input_, group_type="tp", last_dimension=False, in_place=False, **details):
        replay = active()
        if replay is None:
            return output
        with replay_range(), torch.no_grad():
            members = groups()[group_type]
            value = replay.reconstruct(kind, input_, members, **details)
            if last_dimension:
                value = torch.cat(value.chunk(len(members), dim=0), dim=-1).contiguous()
            if output.shape != value.shape or output.dtype != value.dtype:
                raise ValueError("Fake parallel output layout differs from reconstructed native output")
            if in_place:
                output.copy_(value)
                return output
            return value

    original_reduce = profiler.reduce_wrapper
    original_allreduce = profiler.allreduce_wrapper
    original_exchange = mappings._profiled_all_to_all_single
    original_expert_gather = mappings._gather_along_first_dim_expert_parallel
    original_preprocess = token_dispatcher.MoEAlltoAllTokenDispatcher.preprocess

    @wraps(original_expert_gather)
    def expert_gather(input_, func=None):
        output = original_expert_gather(input_, func=func)
        replay = active()
        if replay is None:
            return output
        with replay_range(), torch.no_grad():
            return replay.reconstruct("all_gather", input_, groups()["exp"])

    @wraps(original_preprocess)
    def preprocess(self, indices):
        if active() is None:
            return original_preprocess(self, indices)
        # Strict TP2 replay must use the reconstructed gather rather than the
        # synthetic routing table normally supplied by fake MoE dispatch.
        routing_counts = self.config.num_global_tokens_per_expert
        del self.config.num_global_tokens_per_expert
        try:
            return original_preprocess(self, indices)
        finally:
            self.config.num_global_tokens_per_expert = routing_counts

    @wraps(original_reduce)
    def reduce(input_, func=None, op=torch.distributed.ReduceOp.SUM, async_op=False, tp_group=None):
        result = original_reduce(input_, func=func, op=op, async_op=async_op, tp_group=tp_group)
        replay_output(input_, "all_reduce", input_, in_place=True, op=str(op).split(".")[-1])
        return result

    @wraps(original_allreduce)
    def allreduce(input_, tp_group=None, async_op=False, func=None, overlap_op=None):
        result = original_allreduce(input_, tp_group=tp_group, async_op=async_op,
                                   func=func, overlap_op=overlap_op)
        replay_output(input_, "all_reduce", input_, in_place=True)
        return result

    def mapping(original, kind, last_dimension):
        @wraps(original)
        def collective(input_, *args, **kwargs):
            output = original(input_, *args, **kwargs)
            return replay_output(output, kind, input_, last_dimension=last_dimension)
        return collective

    @wraps(original_exchange)
    def exchange(input_, output_split_sizes, input_split_sizes, group, group_type, is_scaling_mode=False):
        output = original_exchange(input_, output_split_sizes, input_split_sizes,
                                   group, group_type, is_scaling_mode)
        if not is_scaling_mode:
            return output
        return replay_output(output, "all_to_all", input_, group_type,
                    input_splits=input_split_sizes, output_splits=output_split_sizes)

    operations = {
        "_gather_along_first_dim": ("all_gather", False),
        "_gather_along_last_dim": ("all_gather", True),
        "_reduce_scatter_along_first_dim": ("reduce_scatter", False),
    }
    with ExitStack() as patches:
        patches.enter_context(patch.object(profiler, "reduce_wrapper", reduce))
        patches.enter_context(patch.object(profiler, "allreduce_wrapper", allreduce))
        patches.enter_context(patch.object(layers, "allreduce_wrapper", allreduce))
        patches.enter_context(patch.object(mappings, "_profiled_all_to_all_single", exchange))
        patches.enter_context(patch.object(mappings, "_gather_along_first_dim_expert_parallel", expert_gather))
        patches.enter_context(patch.object(token_dispatcher, "_gather_along_first_dim_expert_parallel", expert_gather))
        patches.enter_context(patch.object(token_dispatcher.MoEAlltoAllTokenDispatcher, "preprocess", preprocess))
        for name, (kind, last_dimension) in operations.items():
            replacement = mapping(getattr(mappings, name), kind, last_dimension)
            patches.enter_context(patch.object(mappings, name, replacement))
            if name in ("_gather_along_first_dim", "_reduce_scatter_along_first_dim"):
                patches.enter_context(patch.object(layers, name, replacement))
        yield
