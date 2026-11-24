"""Replay qualified target TP/EP sends through the native Torch call sites."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
import gc
import inspect
import json
from pathlib import Path
from unittest.mock import patch

from audit_old_dense_work import deterministic_backward, tensor_identity
from capture_target_qwen_parallel_inputs import patch_target_tp_collective_aliases, target_parallel_groups
from parallel_collective_replay import assemble_collective
from qwen_parallel_replay import ParallelCollectiveReplay


class _TimedStepReplay:
    """Pre-load peer operands before a timed step and verify local sends after it."""

    def __init__(self, directory, rank, step, readiness):
        import torch

        self.rank = rank
        self.verifier = ParallelCollectiveReplay(directory, rank, step, readiness)
        self.pin_memory = torch.cuda.is_available()
        self.plans = []
        self.pending = []
        self.used_cuda = False
        self.counts = {}

        records_by_peer_ordinal = {}
        peer_files = {}
        for index, (key, record) in enumerate(self.verifier.indexes[rank].items()):
            group, group_ordinal = key
            peers = {peer: self.verifier.indexes[peer][key] for peer in group}
            for peer, metadata in peers.items():
                if any(metadata[field] != record[field] for field in ("step", "members", "group_ordinal", "kind", "op")):
                    raise ValueError("Native peer parallel metadata differs from the current boundary")
                path = self.verifier.directory / f"rank{peer}" / f"step{step}" / f"collective{metadata['ordinal']}.pt"
                stat = path.stat()
                if stat.st_size != metadata["bytes"] or stat.st_mtime_ns != metadata["mtime_ns"]:
                    raise ValueError("Native parallel operand file changed after qualification")
                peer_files[(index, peer)] = (path, metadata)
            records_by_peer_ordinal[index] = (key, record, peers)

        def load_payload(item):
            pair, (path, metadata) = item
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if (any(payload[field] != metadata[field]
                    for field in ("rank", "step", "members", "ordinal", "group_ordinal", "kind", "op"))
                    or tensor_identity(payload["input"]) != metadata["input_identity"]):
                raise ValueError("Native parallel send changed after qualification")
            kind = metadata["kind"]
            if kind == "all_to_all" and any(payload[field] != metadata[field]
                    for field in ("input_splits", "output_splits")):
                raise ValueError("Native all-to-all splits changed after qualification")
            if kind == "reduce_scatter" and payload.get("input_splits") != metadata.get("input_splits"):
                raise ValueError("Native reduce-scatter splits changed after qualification")
            return pair, payload["input"]

        loaded_inputs = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            for pair, tensor in pool.map(load_payload, peer_files.items()):
                loaded_inputs[pair] = tensor

        self._by_key = {}
        for index, (key, record, peers) in records_by_peer_ordinal.items():
            inputs = {peer: loaded_inputs[(index, peer)] for peer in record["members"]}
            output = assemble_collective(record, inputs, peers)
            if tensor_identity(output) != record["output_identity"]:
                raise ValueError("Current local plus native peer sends do not reconstruct the native result")
            expected_local = inputs[rank].contiguous()
            if self.pin_memory:
                captured_local = torch.empty(expected_local.shape, dtype=expected_local.dtype, pin_memory=True)
                output_cpu = torch.empty(output.shape, dtype=output.dtype, pin_memory=True)
                output_cpu.copy_(output)
            else:
                captured_local = torch.empty(expected_local.shape, dtype=expected_local.dtype)
                output_cpu = output.contiguous()
            self._by_key[key] = {
                "record": record,
                "peers": peers,
                "expected_local": expected_local,
                "captured_local": captured_local,
                "expected_output": output_cpu,
            }
        del loaded_inputs
        gc.collect()

    def replay_into(self, kind, local_input, write, members, *, op="SUM", input_splits=None, output_splits=None):
        import torch

        group = tuple(members)
        group_ordinal = self.counts.get(group, 0)
        key = (group, group_ordinal)
        if key not in self._by_key:
            raise ValueError("Fake issued an unqualified or repeated parallel boundary")
        plan = self._by_key[key]
        record = plan["record"]
        if record["kind"] != kind or record["op"] != op:
            raise ValueError("Fake parallel operation or per-group order differs from native")
        total_dim0 = sum(t.size(0) for t in local_input) if isinstance(local_input, (list, tuple)) else local_input.size(0)
        if kind == "all_to_all":
            sent = list(input_splits) if input_splits is not None else [total_dim0 // len(group)] * len(group)
            received = list(output_splits) if output_splits is not None else [total_dim0 // len(group)] * len(group)
            if sent != record["input_splits"] or received != record["output_splits"]:
                raise ValueError("Fake all-to-all splits differ from native")
        if kind == "reduce_scatter":
            sent = list(input_splits) if input_splits is not None else [total_dim0 // len(group)] * len(group)
            expected = record.get("input_splits", [total_dim0 // len(group)] * len(group))
            if sent != expected:
                raise ValueError("Fake reduce-scatter splits differ from native")
        peers = plan["peers"]
        if kind == "all_gather" and output_splits is not None:
            if list(output_splits) != [peer["input_identity"]["shape"][0] for peer in peers.values()]:
                raise ValueError("Fake all-gather splits differ from native")

        expected_local = plan["expected_local"]
        captured_local = plan["captured_local"]
        with torch.no_grad():
            if isinstance(local_input, (list, tuple)):
                if (not local_input or tuple(local_input[0].shape[1:]) != tuple(expected_local.shape[1:])
                        or any(t.dtype != expected_local.dtype for t in local_input)):
                    raise ValueError("Fake local parallel send differs from native; replay refused")
                offset = 0
                for part in local_input:
                    if part.device.type == "cuda":
                        self.used_cuda = True
                        part.record_stream(torch.cuda.current_stream())
                    next_offset = offset + part.size(0)
                    if next_offset > expected_local.size(0):
                        raise ValueError("Fake local parallel send differs from native; replay refused")
                    captured_local[offset:next_offset].copy_(part.detach(), non_blocking=self.pin_memory)
                    offset = next_offset
                if offset != expected_local.size(0):
                    raise ValueError("Fake local parallel send differs from native; replay refused")
            else:
                if local_input.dtype != expected_local.dtype or tuple(local_input.shape) != tuple(expected_local.shape):
                    raise ValueError("Fake local parallel send differs from native; replay refused")
                if local_input.device.type == "cuda":
                    self.used_cuda = True
                    local_input.record_stream(torch.cuda.current_stream())
                captured_local.copy_(local_input.detach(), non_blocking=self.pin_memory)
            write(plan["expected_output"])
        self.pending.append((record, list(group), kind, captured_local, expected_local))
        self.counts[group] = group_ordinal + 1

    def finish(self):
        import torch

        if self.used_cuda:
            torch.cuda.synchronize()
        if len(self.pending) != len(self.verifier.indexes[self.rank]):
            raise ValueError("Fake did not consume every qualified native parallel boundary")
        results = []
        for record, members, kind, captured_local, expected_local in self.pending:
            if not torch.equal(captured_local, expected_local):
                raise ValueError("Fake local parallel send differs from native; replay refused")
            results.append({
                "rank": self.rank,
                "step": self.verifier.step,
                "ordinal": record["ordinal"],
                "group_ordinal": record["group_ordinal"],
                "members": members,
                "kind": kind,
                "local_input_exact": True,
                "input_only_output_exact": True,
            })
        return results


@contextmanager
def replay_target_parallel_inputs(directory, readiness, deterministic, replay_range=None):
    """Preserve native buffers/work handles and reconstruct results from peer sends."""
    import torch
    from torch.distributed import distributed_c10d
    from megatron.training import get_args
    import megatron.training.training as training

    distributed = torch.distributed
    names = ("all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor", "reduce_scatter", "all_to_all_single")
    originals = {name: getattr(distributed, name) for name in names}
    active = None
    ordinal = 0
    results = []
    original_step = training.train_step
    cached_group_ids = None
    cached_group_ranks = {}

    def resolve_members(group):
        nonlocal cached_group_ids
        if group is None:
            return None
        if replay_range is None:
            if not any(group is candidate for candidate in target_parallel_groups()):
                return None
            return distributed.get_process_group_ranks(group)
        if cached_group_ids is None:
            groups = target_parallel_groups()
            cached_group_ids = {id(candidate) for candidate in groups}
            for candidate in groups:
                cached_group_ranks[id(candidate)] = distributed.get_process_group_ranks(candidate)
        return cached_group_ranks.get(id(group))

    def collective(kind, input_, group, execute, write, async_op, **details):
        if active is None:
            return execute()
        members = resolve_members(group)
        if members is None:
            return execute()
        # Strict input replay supplies communication results itself. Torch's
        # FakeProcessGroup allgather copies the local send into every peer slot,
        # which fails for the native dispatcher's unequal receive sizes.
        with replay_range() if replay_range is not None else nullcontext():
            if isinstance(active, _TimedStepReplay):
                active.replay_into(kind, input_, write, members, **details)
            else:
                value = active.reconstruct(kind, input_.detach().clone(), members, **details)
                with torch.no_grad():
                    write(value)
        if async_op:
            future = torch.futures.Future()
            future.set_result(None)
            return torch._C._distributed_c10d._create_work_from_future(future)
        return None

    def write_tensor(output, value):
        if output.shape != value.shape or output.dtype != value.dtype:
            raise ValueError("Target fake parallel receive layout differs from native")
        if output.device.type == "cuda" and replay_range is not None:
            output.copy_(value, non_blocking=True)
        else:
            output.copy_(value)

    @wraps(originals["all_reduce"])
    def all_reduce(tensor, op=distributed.ReduceOp.SUM, group=None, async_op=False):
        return collective("all_reduce", tensor, group,
            lambda: originals["all_reduce"](tensor, op=op, group=group, async_op=async_op),
            lambda value: write_tensor(tensor, value), async_op, op=str(op).split(".")[-1])

    @wraps(originals["all_gather"])
    def all_gather(tensor_list, tensor, group=None, async_op=False):
        def write(value):
            chunks = value.split([item.size(0) for item in tensor_list], dim=0)
            for output, chunk in zip(tensor_list, chunks, strict=True):
                write_tensor(output, chunk)
        return collective("all_gather", tensor, group,
            lambda: originals["all_gather"](tensor_list, tensor, group=group, async_op=async_op), write, async_op,
            output_splits=[value.size(0) for value in tensor_list])

    @wraps(originals["all_gather_into_tensor"])
    def all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op=False):
        return collective("all_gather", input_tensor, group,
            lambda: originals["all_gather_into_tensor"](output_tensor, input_tensor, group=group, async_op=async_op),
            lambda value: write_tensor(output_tensor, value), async_op)

    @wraps(originals["reduce_scatter_tensor"])
    def reduce_scatter_tensor(output, input, op=distributed.ReduceOp.SUM, group=None, async_op=False):
        return collective("reduce_scatter", input, group,
            lambda: originals["reduce_scatter_tensor"](output, input, op=op, group=group, async_op=async_op),
            lambda value: write_tensor(output, value), async_op, op=str(op).split(".")[-1])

    @wraps(originals["reduce_scatter"])
    def reduce_scatter(output, input_list, op=distributed.ReduceOp.SUM, group=None, async_op=False):
        if replay_range is None:
            input_ = torch.cat(input_list, dim=0)
        else:
            input_ = input_list
        return collective("reduce_scatter", input_, group,
            lambda: originals["reduce_scatter"](output, input_list, op=op, group=group, async_op=async_op),
            lambda value: write_tensor(output, value), async_op, op=str(op).split(".")[-1],
            input_splits=[value.size(0) for value in input_list])

    @wraps(originals["all_to_all_single"])
    def all_to_all_single(output, input, output_split_sizes=None, input_split_sizes=None, group=None, async_op=False):
        return collective("all_to_all", input, group,
            lambda: originals["all_to_all_single"](output, input, output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes, group=group, async_op=async_op),
            lambda value: write_tensor(output, value), async_op,
            input_splits=input_split_sizes, output_splits=output_split_sizes)

    @wraps(original_step)
    def train_step(*args, **kwargs):
        nonlocal active, ordinal
        rank = get_args().rank
        if replay_range is not None:
            active = _TimedStepReplay(directory, rank, ordinal, readiness)
        else:
            active = ParallelCollectiveReplay(directory, rank, ordinal, readiness)
        try:
            with deterministic_backward(deterministic):
                result = original_step(*args, **kwargs)
            checks = active.finish()
            results.append({"step": ordinal, "checks": checks,
                "deterministic_graph_scope": "train_step" if deterministic else None})
            ordinal += 1
            return result
        finally:
            active = None

    replacements = {"all_reduce": all_reduce, "all_gather": all_gather,
        "all_gather_into_tensor": all_gather_into_tensor, "reduce_scatter_tensor": reduce_scatter_tensor,
        "reduce_scatter": reduce_scatter, "all_to_all_single": all_to_all_single}
    with ExitStack() as patches:
        patches.enter_context(patch.object(training, "train_step", train_step))
        for name, function in replacements.items():
            patches.enter_context(patch.object(distributed, name, function))
            patches.enter_context(patch.object(distributed_c10d, name, function))
        patches.enter_context(patch_target_tp_collective_aliases(distributed))
        yield results


class _TimedReductionReplay:
    """Pre-load reduction operands before a timed step and verify local inputs after it."""

    def __init__(self, directory, rank, step, qualification=None, *,
                 bucket_layout=None, bucket_by_tensor=None):
        import torch
        from dense_reduction_replay import (
            REDUCTIONS,
            exact_scalar_reduction,
            peer_collective,
            scalar_sum,
            simple_ring_sum,
            tree_sum_reduction,
        )

        self.directory = Path(directory)
        self.ring_schedule = qualification.get("ring_schedule") if qualification is not None else None
        self.scalar_schedule = qualification["scalar_schedule"] if qualification is not None else None
        self.rank = rank
        self.step = step
        self.ordinal = 0
        self.pin_memory = torch.cuda.is_available()
        self.used_cuda = False
        self.bucket_layout = bucket_layout
        self.bucket_by_tensor = bucket_by_tensor or {}
        self.seen_buckets = []
        if self.bucket_layout is not None:
            identities = [json.dumps(row, sort_keys=True) for row in self.bucket_layout]
            if not identities or len(identities) != len(set(identities)):
                raise ValueError("Native Qwen overlap bucket layout is empty or duplicated")
            if any(rank not in row["group_ranks"] for row in self.bucket_layout):
                raise ValueError("Native Qwen overlap bucket layout omits this logical rank")
        report = json.loads(self._report_path(rank).read_text())
        if not report.get("completed") or report["rank"] != rank or report["step"] != step:
            raise ValueError("Native collective operands are incomplete or from another step")
        self.records = report["records"]
        remote_reports = {}
        peer_records = {}
        unique_paths = set()
        for ordinal, record in enumerate(self.records):
            unique_paths.add(record["path"])
            remote_records = {}
            for remote_rank in record["members"]:
                if remote_rank == rank:
                    continue
                if remote_rank not in remote_reports:
                    remote_report = json.loads(self._report_path(remote_rank).read_text())
                    if not remote_report.get("completed"):
                        raise ValueError("Native remote collective operands are incomplete")
                    remote_reports[remote_rank] = remote_report["records"]
                remote_record = peer_collective(self.records, ordinal, remote_reports[remote_rank])
                remote_records[remote_rank] = remote_record
                unique_paths.add(remote_record["path"])
            peer_records[ordinal] = remote_records

        payloads = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            for path_str, payload in pool.map(
                lambda path_str: (path_str, torch.load(path_str, map_location="cpu", weights_only=True)),
                sorted(unique_paths),
            ):
                payloads[path_str] = payload

        self.plans = []
        for ordinal, record in enumerate(self.records):
            local = payloads[record["path"]]
            local_input = local["input"]
            members = list(record["members"])
            op = record["op"]
            if self.rank not in members or (
                len(members) not in (1, 2, 4)
                and not (len(members) == 8 and local_input.numel() == 1 and local_input.dtype == torch.float32 and op == "SUM")
                and not exact_scalar_reduction(local_input, op)
            ):
                raise ValueError("Qualified replay requires supported arithmetic for its logical group")
            if op not in REDUCTIONS:
                raise ValueError("Dense native workload has an unsupported reduction operation")
            scalar_tree, schedule = self._select_schedule(
                local_input, op, members, tree_sum_reduction, exact_scalar_reduction
            )
            inputs = {self.rank: local_input}
            for remote_rank in members:
                if remote_rank == self.rank:
                    continue
                remote_record = peer_records[ordinal][remote_rank]
                remote = payloads[remote_record["path"]]
                for key in ("step", "op", "members"):
                    if local[key] != remote[key]:
                        raise ValueError("Remote collective identity differs from local")
                if self.bucket_layout is not None and (
                        local.get("ddp_bucket") != remote.get("ddp_bucket")
                        or local.get("ddp_bucket_metadata") != remote.get("ddp_bucket_metadata")):
                    raise ValueError("Remote Qwen DDP bucket identity differs from local")
                if (
                    remote["rank"] != remote_rank
                    or remote["ordinal"] != remote_record["ordinal"]
                    or remote["input"].shape != local_input.shape
                    or remote["input"].dtype != local_input.dtype
                ):
                    raise ValueError("Remote collective rank/shape/dtype differs from local")
                inputs[remote_rank] = remote["input"]

            if scalar_tree is not None:
                output = scalar_sum([inputs[member] for member in members], scalar_tree)
            elif schedule is not None:
                output = simple_ring_sum([inputs[member] for member in members], schedule)
            else:
                output = inputs[self.rank].clone()
                for remote_rank in members:
                    if remote_rank == self.rank:
                        continue
                    value = inputs[remote_rank]
                    if op == "SUM":
                        output.add_(value)
                    else:
                        output.copy_(REDUCTIONS[op](output, value))

            actual = tensor_identity(output)
            expected = record["output_identity"]
            if not all(actual[key] == expected[key] for key in ("shape", "dtype", "sha256")):
                raise ValueError("Replayed local-plus-remote reduction differs from native")

            expected_local = local_input.contiguous()
            if self.pin_memory:
                captured_local = torch.empty(expected_local.shape, dtype=expected_local.dtype, pin_memory=True)
                output_cpu = torch.empty(output.shape, dtype=output.dtype, pin_memory=True)
                output_cpu.copy_(output)
            else:
                captured_local = torch.empty(expected_local.shape, dtype=expected_local.dtype)
                output_cpu = output.contiguous()

            self.plans.append({
                "ordinal": ordinal,
                "op": op,
                "members": members,
                "expected_local": expected_local,
                "captured_local": captured_local,
                "expected_output": output_cpu,
                "ddp_bucket": bool(record.get("ddp_bucket")),
                "ddp_bucket_metadata": record.get("ddp_bucket_metadata"),
            })
        del payloads, remote_reports, peer_records
        gc.collect()

    def _select_schedule(self, local_input, op, members, tree_sum_reduction, exact_scalar_reduction):
        import torch

        exact_scalar = exact_scalar_reduction(local_input, op)
        if tree_sum_reduction(local_input, op, members) and not exact_scalar:
            if self.scalar_schedule is None or op != "SUM" or local_input.dtype != torch.float32:
                raise ValueError("FP32 scalar SUM requires a qualified scalar schedule")
            qualified = self.scalar_schedule
            if (
                not qualified["passed"]
                or not qualified["execution_completed"]
                or Path(qualified["native_input_directory"]).resolve() != self.directory.resolve()
            ):
                raise ValueError("Scalar schedule is unqualified or belongs to different native operands")
            group = next(
                (row for row in qualified["groups"] if row["members"] == members
                 and row.get("shape", [1]) == list(local_input.shape)),
                None,
            )
            if group is None or self.step not in group["steps"]:
                raise ValueError("Native scalar group or step is absent from the qualified schedule")
            return group["tree"], None
        if len(members) == 4 and not exact_scalar:
            if self.ring_schedule is None or op != "SUM":
                raise ValueError("Four-member SUM replay requires an explicit qualified ring schedule")
            if Path(self.ring_schedule["native_input_directory"]).resolve() != self.directory.resolve():
                raise ValueError("Ring schedule belongs to different native operands")
            group = next((row for row in self.ring_schedule["groups"] if row["members"] == members), None)
            if group is None:
                raise ValueError("Native group is absent from the qualified ring schedule")
            return None, dict(self.ring_schedule["parameters"], cycle=group["cycle"])
        return None, None

    def _report_path(self, rank):
        return self.directory / f"rank{rank}" / f"step{self.step}" / "collectives.json"

    def capture_local(self, tensor, op, members):
        import torch

        if self.ordinal >= len(self.plans):
            raise ValueError("Fake issued more collectives than native")
        plan = self.plans[self.ordinal]
        members = list(members)
        if plan["members"] != members or plan["op"] != op:
            raise ValueError("Fake collective group/order/op differs from native")
        runtime_bucket = self.bucket_by_tensor.get(id(tensor))
        if self.bucket_layout is not None:
            if plan["ddp_bucket"] != (runtime_bucket is not None):
                raise ValueError("Fake Qwen collective bucket identity differs from native")
            if runtime_bucket is not None:
                if runtime_bucket not in self.bucket_layout or runtime_bucket != plan["ddp_bucket_metadata"]:
                    raise ValueError("Fake Qwen DDP bucket metadata/order differs from native")
                if members != runtime_bucket["group_ranks"]:
                    raise ValueError("Fake Qwen DDP bucket participants differ from native layout")
                self.seen_buckets.append(runtime_bucket)
        elif plan["ddp_bucket"]:
            raise ValueError("Native Qwen DDP bucket operands require a published bucket layout")
        expected_local = plan["expected_local"]
        if tensor.shape != expected_local.shape or tensor.dtype != expected_local.dtype:
            raise ValueError("Fake local collective shape/dtype differs from native")
        if tensor.device.type == "cuda":
            self.used_cuda = True
            tensor.record_stream(torch.cuda.current_stream())
        plan["captured_local"].copy_(tensor.detach(), non_blocking=self.pin_memory)
        self.ordinal += 1
        return plan

    def write_output(self, tensor, plan):
        import torch

        if tensor.device.type == "cuda":
            self.used_cuda = True
        tensor.copy_(plan["expected_output"], non_blocking=self.pin_memory)

    def finish(self):
        import torch

        if self.used_cuda:
            torch.cuda.synchronize()
        if self.ordinal != len(self.plans):
            raise ValueError("Fake did not consume every native collective")
        if self.bucket_layout is not None:
            if sorted(json.dumps(row, sort_keys=True) for row in self.seen_buckets) != sorted(
                    json.dumps(row, sort_keys=True) for row in self.bucket_layout):
                raise ValueError("Fake did not consume every native Qwen DDP bucket exactly once")
        results = []
        for plan in self.plans:
            if not torch.equal(plan["captured_local"], plan["expected_local"]):
                raise ValueError("Fake local collective input differs from native; replay refused")
            results.append({
                "ordinal": plan["ordinal"],
                "op": plan["op"],
                "members": plan["members"],
                "local_input_exact": True,
                "output_exact": True,
                **({"ddp_bucket_metadata": plan["ddp_bucket_metadata"]}
                   if plan["ddp_bucket_metadata"] is not None else {}),
            })
        return results


@contextmanager
def replay_qwen_timed_steps(native_directory, audit, replay_range, qualification=None, *,
                             case, native_business=None):
    """Pre-load native reductions before a timed step and verify local sends after it."""
    import torch
    import megatron.training.training as training
    from target_dense_replay import restore_initial_state, restore_rng_state
    from target_timing_cases import get_case

    case = get_case(case)

    original_step = training.train_step
    signature = inspect.signature(original_step)
    original_reduce = torch.distributed.all_reduce
    ordinal = 0
    active = None
    results = []

    @wraps(original_reduce)
    def all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        if active is not None:
            group = group if group is not None else torch.distributed.group.WORLD
            members = torch.distributed.get_process_group_ranks(group)
            with replay_range(), torch.no_grad():
                plan = active.capture_local(tensor, str(op).split(".")[-1], members)
            result = original_reduce(tensor, op=op, group=group, async_op=async_op)
            with replay_range(), torch.no_grad():
                active.write_output(tensor, plan)
            return result
        return original_reduce(tensor, op=op, group=group, async_op=async_op)

    @wraps(original_step)
    def step(*args, **kwargs):
        nonlocal ordinal, active
        bound = signature.bind(*args, **kwargs)
        if torch.distributed.get_backend() != "fake":
            raise ValueError("Dense timing replay requires the native fake transport backend")
        if ordinal >= len(audit["steps"]):
            raise ValueError("Fake timing issued more steps than the native audit")
        if ordinal == 0:
            rng = restore_initial_state(
                bound.arguments["model"],
                bound.arguments["optimizer"],
                bound.arguments["opt_param_scheduler"],
                audit["initial_state"]["path"],
                audit,
            )
            restore_rng_state(rng)
        bucket_layout = bucket_by_tensor = None
        if case.overlap_grad_reduce:
            from target_work_audit import gradient_bucket_layout
            bucket_layout = case.bucket_layout(audit["logical_rank"], native_business)
            actual_layout, bucket_by_tensor = gradient_bucket_layout(bound.arguments["model"], torch.distributed)
            if actual_layout != bucket_layout:
                raise ValueError("Fake Qwen runtime DDP bucket layout differs from native published layout")
        active = _TimedReductionReplay(
            Path(native_directory) / "samples/audit/reductions",
            audit["logical_rank"],
            ordinal,
            qualification, bucket_layout=bucket_layout, bucket_by_tensor=bucket_by_tensor,
        )
        try:
            result = original_step(*args, **kwargs)
            results.append({"ordinal": ordinal, "collectives": active.finish()})
            ordinal += 1
            return result
        finally:
            active = None

    with patch.object(training, "train_step", step), patch.object(torch.distributed, "all_reduce", all_reduce):
        yield results
    if ordinal != len(audit["steps"]):
        raise ValueError("Fake timing did not consume every native step")

