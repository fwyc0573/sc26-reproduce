"""Capture native collective operands and replay qualified local-plus-peer reductions."""

from itertools import combinations
import json
from pathlib import Path

import torch

from audit_old_dense_work import tensor_identity


REDUCTIONS = {"SUM": torch.add, "MAX": torch.maximum, "MIN": torch.minimum}


class DenseReductionCapture:
    """Retain each actual local operand and its reduced-output identity."""

    def __init__(self, directory, rank, step, output_directory=None):
        self.directory = Path(directory) / f"rank{rank}" / f"step{step}"
        self.output_directory = (Path(output_directory) / f"rank{rank}" / f"step{step}"
                                 if output_directory is not None else None)
        self.rank = rank
        self.step = step
        self.records = []

    def all_reduce(self, tensor, op, members, original):
        import torch

        if self.rank not in members:
            raise ValueError("Native operand capture rank is absent from its collective group")
        ordinal = len(self.records)
        record = {"rank": self.rank, "step": self.step, "ordinal": ordinal,
                  "op": op, "members": list(members), "input_identity": tensor_identity(tensor)}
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



class DenseReductionReplay:
    """Validate local work before adding an actual remote operand; never copy a result."""

    def __init__(self, directory, rank, step, ring_schedule=None, scalar_schedule=None):
        self.directory = Path(directory)
        self.ring_schedule = ring_schedule
        self.scalar_schedule = scalar_schedule
        self.rank = rank
        self.step = step
        self.ordinal = 0
        self.results = []
        report = json.loads(self._report_path(rank).read_text())
        if not report.get("completed") or report["rank"] != rank or report["step"] != step:
            raise ValueError("Native collective operands are incomplete or from another step")
        self.records = report["records"]

    def _report_path(self, rank):
        return self.directory / f"rank{rank}" / f"step{self.step}" / "collectives.json"

    def all_reduce(self, tensor, op, members):
        import torch

        if self.ordinal >= len(self.records):
            raise ValueError("Fake issued more collectives than native")
        record = self.records[self.ordinal]
        members = list(members)
        if len(members) not in (1, 2, 4) or self.rank not in members:
            raise ValueError("Qualified replay requires a one-, two- or four-member logical group")
        if op not in REDUCTIONS:
            raise ValueError("Dense native workload has an unsupported reduction operation")
        schedule = None
        scalar_tree = None
        integer_scalar_sum = (len(members) == 4 and tensor.numel() == 1
                              and tensor.dtype == torch.int32 and op == "SUM")
        if len(members) == 4 and tensor.numel() == 1 and not integer_scalar_sum:
            if self.scalar_schedule is None or op != "SUM" or tensor.dtype != torch.float32:
                raise ValueError("Four-member FP32 scalar SUM requires a qualified scalar schedule")
            qualified = self.scalar_schedule
            if (not qualified["passed"] or not qualified["execution_completed"]
                    or Path(qualified["native_input_directory"]).resolve() != self.directory.resolve()):
                raise ValueError("Scalar schedule is unqualified or belongs to different native operands")
            group = next((row for row in qualified["groups"] if row["members"] == members), None)
            if group is None or self.step not in group["steps"]:
                raise ValueError("Native scalar group or step is absent from the qualified schedule")
            scalar_tree = group["tree"]
        elif len(members) == 4 and not integer_scalar_sum:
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
        local = torch.load(record["path"], map_location="cpu", weights_only=True)
        if tensor.shape != local["input"].shape or tensor.dtype != local["input"].dtype:
            raise ValueError("Fake local collective shape/dtype differs from native")
        if not torch.equal(tensor.detach().cpu(), local["input"]):
            raise ValueError("Fake local collective input differs from native; replay refused")
        inputs = {}
        inputs[self.rank] = tensor.detach().cpu()
        for remote_rank in members:
            if remote_rank == self.rank:
                continue
            remote_report = json.loads(self._report_path(remote_rank).read_text())
            if not remote_report.get("completed"):
                raise ValueError("Native remote collective operands are incomplete")
            remote_record = peer_collective(self.records, self.ordinal, remote_report["records"])
            remote = torch.load(remote_record["path"], map_location="cpu", weights_only=True)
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
            candidate = next((value for name, value in four_member_sums(values) if name == scalar_tree), None)
            if candidate is None:
                raise ValueError("Qualified scalar addition tree is unknown")
            tensor.copy_(candidate.to(device=tensor.device))
        elif schedule is not None:
            tensor.copy_(simple_ring_sum([inputs[rank] for rank in members], schedule).to(device=tensor.device))
        else:
            for remote_rank in members:
                if remote_rank == self.rank:
                    continue
                value = inputs[remote_rank].to(device=tensor.device)
                if op == "SUM":
                    tensor.add_(value)
                else:
                    tensor.copy_(REDUCTIONS[op](tensor, value))
        actual = tensor_identity(tensor)
        expected = record["output_identity"]
        matches = all(actual[key] == expected[key] for key in ("shape", "dtype", "sha256"))
        self.results.append({"ordinal": self.ordinal, "op": op, "members": members,
                             "local_input_exact": True, "output_exact": matches})
        if not matches:
            raise ValueError("Replayed local-plus-remote reduction differs from native")
        self.ordinal += 1

    def finish(self):
        if self.ordinal != len(self.records):
            raise ValueError("Fake did not consume every native collective")
        return self.results
