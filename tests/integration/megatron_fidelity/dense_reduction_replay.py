"""Capture native collective operands and replay qualified local-plus-peer reductions."""

from itertools import combinations
import json
from pathlib import Path

import torch

from audit_old_dense_work import tensor_identity
from tensor_difference import tensor_difference


REDUCTIONS = {"SUM": torch.add, "MAX": torch.maximum, "MIN": torch.minimum}


def exact_scalar_reduction(tensor, op):
    """Identify status reductions whose arithmetic is independent of rank order."""
    return tensor.numel() == 1 and (op in ("MIN", "MAX")
        or (op == "SUM" and tensor.dtype == torch.int32))


class DenseReductionCapture:
    """Retain each actual local operand and its reduced-output identity."""

    def __init__(self, directory, rank, step, output_directory=None):
        self.directory = Path(directory) / f"rank{rank}" / f"step{step}"
        self.output_directory = (Path(output_directory) / f"rank{rank}" / f"step{step}"
                                 if output_directory is not None else None)
        self.rank = rank
        self.step = step
        self.records = []
        self.role = None
        self.ddp_bucket_by_tensor = None

    def all_reduce(self, tensor, op, members, original):
        import torch

        if self.rank not in members:
            raise ValueError("Native operand capture rank is absent from its collective group")
        ordinal = len(self.records)
        record = {"rank": self.rank, "step": self.step, "ordinal": ordinal,
                  "op": op, "members": list(members), "input_identity": tensor_identity(tensor)}
        if self.role is not None:
            record["role"] = self.role(tensor, op, members)
        if self.ddp_bucket_by_tensor is not None:
            bucket = self.ddp_bucket_by_tensor.get(id(tensor))
            record["ddp_bucket"] = bucket is not None
            if bucket is not None:
                if list(members) != bucket["group_ranks"]:
                    raise ValueError("Native DDP bucket reduction group differs from its bucket buffer")
                record["ddp_bucket_metadata"] = bucket
        self.directory.mkdir(parents=True, exist_ok=True)
        destination = self.directory / f"collective{ordinal}.pt"
        with destination.open("xb") as output:
            torch.save(dict(record, input=tensor.detach().cpu()), output)
        result = original()
        record.update(path=str(destination), bytes=destination.stat().st_size,
                      output_identity=tensor_identity(tensor))
        if self.output_directory is not None:
            self.output_directory.mkdir(parents=True, exist_ok=True)
            output_path = self.output_directory / f"collective{ordinal}.pt"
            with output_path.open("xb") as output:
                torch.save(dict(record, output=tensor.detach().cpu()), output)
            record.update(output_path=str(output_path), output_bytes=output_path.stat().st_size)
        self.records.append(record)
        return result

    def finish(self):
        destination = self.directory / "collectives.json"
        with destination.open("x") as output:
            output.write(json.dumps({"rank": self.rank, "step": self.step,
                "completed": True, "records": self.records}, indent=2) + "\n")
        return destination


def four_member_sums(inputs):
    """Evaluate the fifteen distinct binary FP32 addition trees for four operands."""
    for pair in combinations(range(4), 2):
        remaining = [index for index in range(4) if index not in pair]
        for third, last in (remaining, remaining[::-1]):
            name = f"((({pair[0]}+{pair[1]})+{third})+{last})"
            yield name, ((inputs[pair[0]] + inputs[pair[1]]) + inputs[third]) + inputs[last]
    for second in range(1, 4):
        remaining = [index for index in range(1, 4) if index != second]
        name = f"((0+{second})+({remaining[0]}+{remaining[1]}))"
        yield name, (inputs[0] + inputs[second]) + (inputs[remaining[0]] + inputs[remaining[1]])


def scalar_sum_trees(inputs):
    """Enumerate commutative binary sum trees for the observed scalar groups."""
    from functools import lru_cache

    @lru_cache(None)
    def sums(mask):
        if mask & (mask - 1) == 0:
            index = mask.bit_length() - 1
            return [(str(index), inputs[index])]
        first = mask & -mask
        subset = (mask - 1) & mask
        results = []
        while subset:
            other = mask ^ subset
            if subset & first and other:
                for left, a in sums(subset):
                    for right, b in sums(other):
                        results.append((f"({left}+{right})", a + b))
            subset = (subset - 1) & mask
        return results

    if len(inputs) not in (4, 8):
        raise ValueError("Scalar sum qualification requires four or eight inputs")
    return sums((1 << len(inputs)) - 1)


def scalar_sum(inputs, tree):
    """Evaluate the qualified addition tree using every original scalar once."""
    import ast

    leaves = []

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            leaves.append(node.value)
            return inputs[node.value]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return evaluate(node.left) + evaluate(node.right)
        raise ValueError("Qualified scalar addition tree is invalid")

    value = evaluate(ast.parse(tree, mode="eval").body)
    if sorted(leaves) != list(range(len(inputs))):
        raise ValueError("Qualified scalar tree must use each input once")
    return value


def channel_ring_sum(inputs, channels, chunk_elements, cycle):
    """Apply NCCL v2.28.9 channel-local cell and tail partitioning."""
    import torch

    elements = inputs[0].numel()
    # enqueue.cc partitions SIMPLE allreduce traffic into 16 KiB cells.
    cell_elements = (16 << 10) // 2 // inputs[0].element_size()
    cells = (elements + cell_elements - 1) // cell_elements
    count = ((cells + channels - 1) // channels) * cell_elements
    output = torch.empty_like(inputs[0])
    for channel in range(channels):
        grid_offset = channel * count
        channel_count = min(count, elements - grid_offset)
        for elem_offset in range(0, channel_count, len(cycle) * chunk_elements):
            remaining = channel_count - elem_offset
            actual_chunk = chunk_elements
            if remaining < len(cycle) * chunk_elements:
                # runRing aligns the tail to a 16-byte vector of FP32 elements.
                actual_chunk = ((remaining + len(cycle) - 1) // len(cycle) + 3) // 4 * 4
            for chunk in range(len(cycle)):
                start = grid_offset + elem_offset + chunk * actual_chunk
                stop = min(start + actual_chunk, grid_offset + channel_count)
                if start >= stop:
                    continue
                order = [cycle[(chunk + offset) % len(cycle)] for offset in range(1, len(cycle) + 1)]
                value = inputs[order[0]][start:stop] + inputs[order[1]][start:stop]
                for rank in order[2:]:
                    value.add_(inputs[rank][start:stop])
                output[start:stop].copy_(value)
    return output


TREE_SUM_SHAPES = {(4, (1,)), (8, (1,)), (4, (2,))}


def tree_sum_reduction(tensor, op, members):
    """Classify the observed scalar and two-component FP32 SUM boundaries."""
    import torch

    return (len(members), tuple(tensor.shape)) in TREE_SUM_SHAPES and tensor.dtype == torch.float32 and op == "SUM"


def simple_ring_sum(inputs, schedule):
    """Apply one fixed SIMPLE ring schedule to the complete qualified FP32 buffer."""
    import torch

    cycle = schedule["cycle"]
    channels = schedule["channels"]
    chunk_elements = schedule["chunk_elements"]
    minimum = schedule["minimum_chunk_elements"]
    if (schedule["protocol"] != "SIMPLE" or len(inputs) != 4
            or sorted(cycle) != list(range(4)) or min(channels, chunk_elements, minimum) <= 0
            or chunk_elements % minimum):
        raise ValueError("The qualified four-member SIMPLE ring schedule is invalid")
    if any(value.ndim != 1 or value.dtype != torch.float32 or value.shape != inputs[0].shape
           or value.device != inputs[0].device for value in inputs):
        raise ValueError("SIMPLE ring replay requires matching flat FP32 operands")
    if schedule.get("layout") == "channel_local":
        return channel_ring_sum(inputs, channels, chunk_elements, cycle)
    if schedule.get("layout") not in (None, "global"):
        raise ValueError("The qualified SIMPLE ring layout is unsupported")
    output = torch.empty_like(inputs[0])
    elements = output.numel()
    loop_elements = len(cycle) * channels * chunk_elements
    for grid_offset in range(0, elements, loop_elements):
        real_chunk = min(chunk_elements,
            (elements - grid_offset + channels * len(cycle) - 1) // (channels * len(cycle)))
        real_chunk = ((real_chunk + minimum - 1) // minimum) * minimum
        for channel in range(channels):
            for chunk in range(len(cycle)):
                start = grid_offset + (channel * len(cycle) + chunk) * real_chunk
                stop = min(start + real_chunk, elements)
                if start >= stop:
                    continue
                order = [cycle[(chunk + offset) % len(cycle)]
                         for offset in range(1, len(cycle) + 1)]
                value = inputs[order[0]][start:stop] + inputs[order[1]][start:stop]
                value.add_(inputs[order[2]][start:stop])
                value.add_(inputs[order[3]][start:stop])
                output[start:stop].copy_(value)
    return output


def peer_collective(reference_records, ordinal, peer_records):
    """Match ordered calls within the same members, preserving each rank's ordinal."""
    reference = reference_records[ordinal]
    members = reference["members"]
    group_ordinal = sum(row["members"] == members for row in reference_records[:ordinal])
    candidates = [row for row in peer_records if row["members"] == members]
    if group_ordinal >= len(candidates):
        raise ValueError("Native peer has fewer collective calls for the same members")
    peer = candidates[group_ordinal]
    if any(peer[key] != reference[key] for key in ("step", "op")) or any(
            peer["input_identity"][key] != reference["input_identity"][key] for key in ("shape", "dtype")):
        raise ValueError("Native peer collective order/op/shape/dtype differs")
    return peer



def load_operand(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def local_snapshot(tensor):
    return tensor.detach().cpu()


# Keep the original two independent calls; the CPU fixture cannot price CUDA D2H.
reconstruction_snapshot = local_snapshot


def to_replay_device(value, device):
    return value.to(device=device)


def check_local(snapshot, reference):
    if not torch.equal(snapshot, reference):
        stats = tensor_difference(snapshot, reference, bitwise=False)
        raise ValueError("Fake local collective input differs from native; replay refused: "
                         + json.dumps(stats, allow_nan=False))


class DenseReductionReplay:
    """Validate local work before adding an actual remote operand; never copy a result."""

    def __init__(self, directory, rank, step, ring_schedule=None, scalar_schedule=None,
                 bucket_layout=None, bucket_by_tensor=None):
        self.directory = Path(directory)
        self.ring_schedule = ring_schedule
        self.scalar_schedule = scalar_schedule
        self.bucket_layout = bucket_layout
        self.bucket_by_tensor = bucket_by_tensor or {}
        self.rank = rank
        self.step = step
        self.ordinal = 0
        self.results = []
        self.seen_buckets = []
        report = self._read_report(rank)
        if not report.get("completed") or report["rank"] != rank or report["step"] != step:
            raise ValueError("Native collective operands are incomplete or from another step")
        self.records = report["records"]
        if self.bucket_layout is not None:
            identities = [json.dumps(row, sort_keys=True) for row in self.bucket_layout]
            if not identities or len(identities) != len(set(identities)):
                raise ValueError("Native overlap bucket layout is empty or duplicated")
            if any(rank not in row["group_ranks"] for row in self.bucket_layout):
                raise ValueError("Native overlap bucket layout omits this logical rank")

    def _report_path(self, rank):
        return self.directory / f"rank{rank}" / f"step{self.step}" / "collectives.json"

    def _read_report(self, rank):
        return json.loads(self._report_path(rank).read_text())

    def _check_input(self, snapshot, reference):
        check_local(snapshot, reference)
        return {"local_input_exact": True}

    def _check_output(self, tensor, record, local, inputs, scalar_tree, evidence):
        actual = tensor_identity(tensor)
        expected = record['output_identity']
        matches = all(actual[key] == expected[key] for key in ('shape', 'dtype', 'sha256'))
        evidence['output_exact'] = matches
        return matches

    def _live_input(self, tensor):
        return reconstruction_snapshot(tensor)

    def _input_snapshots(self, tensor, reference):
        evidence = self._check_input(local_snapshot(tensor), reference)
        return evidence, self._live_input(tensor)

    def _load(self, record, rank):
        return load_operand(record['path'])

    def all_reduce(self, tensor, op, members, *, bucket_metadata=None):
        import torch

        if self.ordinal >= len(self.records):
            raise ValueError("Fake issued more collectives than native")
        record = self.records[self.ordinal]
        members = list(members)
        if self.rank not in members or (len(members) not in (1, 2, 4)
                and not (len(members) == 8 and tensor.numel() == 1 and tensor.dtype == torch.float32 and op == "SUM")
                and not exact_scalar_reduction(tensor, op)):
            raise ValueError("Qualified replay requires supported arithmetic for its logical group")
        if op not in REDUCTIONS:
            raise ValueError("Dense native workload has an unsupported reduction operation")
        schedule = None
        scalar_tree = None
        exact_scalar = exact_scalar_reduction(tensor, op)
        if tree_sum_reduction(tensor, op, members) and not exact_scalar:
            if self.scalar_schedule is None or op != "SUM" or tensor.dtype != torch.float32:
                raise ValueError("FP32 scalar SUM requires a qualified scalar schedule")
            qualified = self.scalar_schedule
            if (not qualified["passed"] or not qualified["execution_completed"]
                    or Path(qualified["native_input_directory"]).resolve() != self.directory.resolve()):
                raise ValueError("Scalar schedule is unqualified or belongs to different native operands")
            group = next((row for row in qualified["groups"] if row["members"] == members
                and row.get("shape", [1]) == list(tensor.shape)), None)
            if group is None or self.step not in group["steps"]:
                raise ValueError("Native scalar group or step is absent from the qualified schedule")
            scalar_tree = group["tree"]
        elif len(members) == 4 and not exact_scalar:
            if self.ring_schedule is None or op != "SUM":
                raise ValueError("Four-member SUM replay requires an explicit qualified ring schedule")
            if Path(self.ring_schedule["native_input_directory"]).resolve() != self.directory.resolve():
                raise ValueError("Ring schedule belongs to different native operands")
            group = next((row for row in self.ring_schedule["groups"] if row["members"] == members), None)
            if group is None:
                raise ValueError("Native group is absent from the qualified ring schedule")
            schedule = dict(self.ring_schedule["parameters"], cycle=group["cycle"])
        if record["members"] != members or record["op"] != op:
            raise ValueError("Fake collective group/order/op differs from native")
        runtime_bucket = bucket_metadata if bucket_metadata is not None else self.bucket_by_tensor.get(id(tensor))
        native_is_bucket = bool(record.get("ddp_bucket"))
        if self.bucket_layout is not None:
            if native_is_bucket != (runtime_bucket is not None):
                raise ValueError("Fake collective bucket identity differs from native")
            if runtime_bucket is not None:
                if runtime_bucket not in self.bucket_layout:
                    raise ValueError("Fake DDP bucket is absent from the native published layout")
                if record.get("ddp_bucket_metadata") != runtime_bucket:
                    raise ValueError("Fake DDP bucket metadata/order differs from native")
                if members != runtime_bucket["group_ranks"]:
                    raise ValueError("Fake DDP bucket participants differ from native layout")
                self.seen_buckets.append(runtime_bucket)
        elif native_is_bucket:
            raise ValueError("Native DDP bucket operands require a published bucket layout")
        local = self._load(record, self.rank)
        if tensor.shape != local["input"].shape or tensor.dtype != local["input"].dtype:
            raise ValueError(f"Fake local collective shape/dtype differs from native: rank={self.rank} "
                             f"step={self.step} ordinal={self.ordinal} members={members} op={op} "
                             f"actual={list(tensor.shape)}/{tensor.dtype} "
                             f"native={list(local['input'].shape)}/{local['input'].dtype}")
        try:
            evidence, live = self._input_snapshots(tensor, local["input"])
        except ValueError as error:
            raise ValueError(f"{error}; rank={self.rank} step={self.step} ordinal={self.ordinal} "
                             f"members={members} op={op}") from None
        inputs = {self.rank: live}
        for remote_rank in members:
            if remote_rank == self.rank:
                continue
            remote_report = self._read_report(remote_rank)
            if not remote_report.get("completed"):
                raise ValueError("Native remote collective operands are incomplete")
            remote_record = peer_collective(self.records, self.ordinal, remote_report["records"])
            remote = self._load(remote_record, remote_rank)
            for key in ("step", "op", "members"):
                if local[key] != remote[key]:
                    raise ValueError("Remote collective identity differs from local")
            if (remote["rank"] != remote_rank or remote["ordinal"] != remote_record["ordinal"]
                    or remote["input"].shape != tensor.shape
                    or remote["input"].dtype != tensor.dtype):
                raise ValueError("Remote collective rank/shape/dtype differs from local")
            inputs[remote_rank] = remote["input"]
        if scalar_tree is not None:
            values = [inputs[rank] for rank in members]
            candidate = scalar_sum(values, scalar_tree)
            tensor.copy_(to_replay_device(candidate, tensor.device))
        elif schedule is not None:
            tensor.copy_(to_replay_device(simple_ring_sum([inputs[rank] for rank in members], schedule), tensor.device))
        else:
            for remote_rank in members:
                if remote_rank == self.rank:
                    continue
                value = to_replay_device(inputs[remote_rank], tensor.device)
                if op == "SUM":
                    tensor.add_(value)
                else:
                    tensor.copy_(REDUCTIONS[op](tensor, value))
        accepted = self._check_output(tensor, record, local, inputs, scalar_tree, evidence)
        self.results.append({"ordinal": self.ordinal, "op": op, "members": members, **evidence,
                             **({"ddp_bucket_metadata": runtime_bucket} if runtime_bucket is not None else {})})
        if not accepted:
            raise ValueError("Replayed local-plus-remote reduction differs from native")
        self.ordinal += 1

    def all_reduce_clone(self, tensor, op, members):
        """Replay a cloned input while retaining its source bucket identity."""
        bucket = self.bucket_by_tensor.get(id(tensor))
        local = tensor.detach().clone()
        self.all_reduce(local, op, members, bucket_metadata=bucket)
        return local

    def finish(self):
        if self.ordinal != len(self.records):
            raise ValueError("Fake did not consume every native collective")
        if self.bucket_layout is not None:
            if sorted(map(lambda row: json.dumps(row, sort_keys=True), self.seen_buckets)) != sorted(
                    map(lambda row: json.dumps(row, sort_keys=True), self.bucket_layout)):
                raise ValueError("Fake did not consume every native DDP bucket exactly once")
        return self.results


class MemoryReductionReplay(DenseReductionReplay):
    """The same reconstruction and buffers, with diagnostics on the original CPU snapshots."""
    def __init__(self, *args, manifest_hashes, pilot, **kwargs):
        self.pilot = pilot
        self.manifest_hashes = manifest_hashes
        self.observed_lanes = None
        super().__init__(*args, **kwargs)

    def _read_report(self, rank):
        from hashlib import sha256
        path = self._report_path(rank)
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != self.manifest_hashes.get(str(path)):
            raise ValueError(f'Changed qualified reduction manifest: {path}')
        return json.loads(raw.decode())

    def _live_input(self, tensor):
        snapshot = super()._live_input(tensor)
        # On CUDA this is already an independent CPU copy. Preserve that property in CPU fixtures.
        return snapshot.clone() if tensor.device.type == "cpu" else snapshot

    def _input_snapshots(self, tensor, reference):
        audited = local_snapshot(tensor)
        if tensor.device.type == 'cpu':  # detach().cpu() aliases the caller in CPU fixtures.
            audited = audited.clone()
        evidence = self._check_input(audited, reference)
        live = self._live_input(tensor)

        def check_snapshot():
            if not torch.equal(audited, live):
                raise ValueError('Live reduction input differs from audited snapshot')
        self.pilot.diagnose(check_snapshot)
        return evidence, live

    def _load(self, record, rank):
        payload = super()._load(record, rank)
        if (record['rank'] != rank or (rank == self.rank and record['ordinal'] != self.ordinal) or
                any(payload[k] != record[k] for k in ('rank', 'ordinal', 'step', 'members', 'op')) or
                tensor_identity(payload['input']) != record['input_identity']):
            raise ValueError('Changed qualified reduction operand or peer identity')
        return payload

    def _check_input(self, snapshot, reference):
        from memory_pilot import finite_cpu, protected_tail
        self.pilot.diagnose(lambda: finite_cpu(snapshot))
        tail = protected_tail(self.records[self.ordinal]['role'])
        if self.observed_lanes is None:
            check_local(snapshot, reference)
        elif tail is not None:
            check_local(snapshot[tail], reference[tail])
        stats = self.pilot.diagnose(lambda: None if torch.equal(snapshot, reference) else
                                    tensor_difference(snapshot, reference, bitwise=False))
        evidence = dict(input_difference=stats, input_sha256=self.pilot.diagnose(lambda: tensor_identity(snapshot)['sha256']))
        if tail is not None:
            evidence['input_protected_sha256'] = self.pilot.diagnose(lambda: tensor_identity(snapshot[tail])['sha256'])
        if self.records[self.ordinal]['role'] == 'loss' and snapshot.shape == (2,):
            evidence['input_values'] = snapshot.tolist()
        return evidence

    def _check_output(self, tensor, record, local, inputs, scalar_tree, evidence):
        from memory_pilot import finite_cpu, protected_tail
        from tensor_difference import chunk_difference, _BLOCK
        expected = record['output_identity']
        members = record['members']
        # PP4 admits qualified scalar trees, singleton/pair reductions and exact status scalars.
        # The in-place branch starts at the live rank, then applies each remote in members order.
        order = members if scalar_tree else [self.rank, *(r for r in members if r != self.rank)]
        def block(start, stop, local_value):
            chunks = [(local_value if r == self.rank else inputs[r]).reshape(-1)[start:stop] for r in order]
            if scalar_tree is not None:
                return scalar_sum(chunks, scalar_tree)
            result = chunks[0]
            for other in chunks[1:]:
                result = REDUCTIONS[record['op']](result, other)
            return result

        def observe(cpu, actual):
            finite_cpu(cpu)
            flat = cpu.reshape(-1)
            evidence.update(role=record['role'], shape=actual['shape'], dtype=actual['dtype'],
                            output_sha256=actual['sha256'], output_difference=None,
                            live_result_matches=all(torch.equal(flat[i:i+_BLOCK], block(i, i+_BLOCK, inputs[self.rank]))
                                                    for i in range(0, flat.numel(), _BLOCK)))
            tail = protected_tail(record['role'])
            if tail is not None:
                evidence['output_protected_sha256'] = tensor_identity(cpu[tail])['sha256']
            if record['role'] == 'loss' and cpu.shape == (2,):
                evidence['loss_values'] = cpu.tolist()
            if actual['sha256'] != expected['sha256']:
                evidence['output_difference'] = chunk_difference(cpu, lambda a,b: block(a,b,local['input']))
        tensor_identity(tensor, inspect_cpu=lambda cpu, actual: self.pilot.diagnose(lambda: observe(cpu, actual)))
        return True
