"""Capture TP/EP operands and independently reconstruct their native outputs."""

from collections import Counter
from contextlib import contextmanager
from functools import wraps
import json
from pathlib import Path

from audit_old_dense_work import tensor_identity


def assemble_collective(record, inputs, peer_records):
    """Calculate a rank's result solely from the group's original send operands."""
    import torch

    members = record["members"]
    position = members.index(record["rank"])
    values = [inputs[rank] for rank in members]

    def reduce():
        if len(values) != 2:
            raise ValueError("This TP2/EP2 diagnostic requires a two-member reduction")
        reducers = {"SUM": torch.add, "MAX": torch.maximum}
        return reducers[record["op"]](*values)

    def scatter():
        value = reduce()
        if "input_splits" in record:
            splits = record["input_splits"]
            if any(peer["input_splits"] != splits for peer in peer_records.values()):
                raise ValueError("Native reduce-scatter split sizes differ across peers")
            return value.split(splits, dim=0)[position].contiguous()
        return value.chunk(len(members), dim=0)[position].contiguous()

    def exchange():
        parts = []
        for rank in members:
            splits = peer_records[rank]["input_splits"]
            count = splits[position]
            if count != record["output_splits"][members.index(rank)]:
                raise ValueError("Native all-to-all sender and receiver splits differ")
            parts.append(inputs[rank].narrow(0, sum(splits[:position]), count))
        return torch.cat(parts, dim=0)

    operations = {"all_reduce": reduce, "all_gather": lambda: torch.cat(values, dim=0),
                  "reduce_scatter": scatter, "all_to_all": exchange}
    return operations[record["kind"]]()


class ParallelCollectiveCapture:
    """Observe original sends and completed results without replacing native tensors."""

    def __init__(self, directory, rank, step):
        self.directory = Path(directory) / f"rank{rank}" / f"step{step}"
        self.rank = rank
        self.step = step
        self.records = []
        self.group_counts = Counter()

    def collective(self, kind, input_, output, members, original, *, op="SUM",
                   input_splits=None, output_splits=None, async_op=False):
        import torch

        members = list(members)
        if self.rank not in members or (len(members) != 2 and not (len(members) == 4 and kind == "all_gather")):
            raise ValueError("Native operand capture requires TP2/EP2 or the joint four-member gather")
        record = {"rank": self.rank, "step": self.step, "ordinal": len(self.records),
                  "group_ordinal": self.group_counts[tuple(members)], "kind": kind,
                  "op": op, "members": members, "async_op": async_op}
        before = input_.detach().cpu().clone()
        record["input_identity"] = tensor_identity(before)
        if kind == "all_to_all":
            record["input_splits"] = [int(value) for value in input_splits] if input_splits is not None else [
                input_.size(0) // len(members)] * len(members)
            record["output_splits"] = [int(value) for value in output_splits] if output_splits is not None else [
                input_.size(0) // len(members)] * len(members)
        elif kind == "reduce_scatter" and input_splits is not None:
            record["input_splits"] = [int(value) for value in input_splits]
        result = original()
        if async_op:
            result.wait()
        value = output() if callable(output) else output
        after = value.detach().cpu().clone()
        record["output_identity"] = tensor_identity(after)
        self.directory.mkdir(parents=True, exist_ok=True)
        destination = self.directory / f"collective{record['ordinal']}.pt"
        with destination.open("xb") as stream:
            torch.save(dict(record, input=before, output=after), stream)
        record.update(path=str(destination), bytes=destination.stat().st_size,
                      mtime_ns=destination.stat().st_mtime_ns)
        self.records.append(record)
        self.group_counts[tuple(members)] += 1
        return result

    def finish(self):
        destination = self.directory / "collectives.json"
        with destination.open("x") as stream:
            stream.write(json.dumps({"scope": "TP2/EP2 operand observation with diagnostic waits; not timing acceptance.",
                "rank": self.rank, "step": self.step, "completed": True,
                "records": self.records}, indent=2) + "\n")
        return destination


@contextmanager
def capture_parallel_collectives(distributed, active, groups):
    """Intercept public Torch primitives, including calls through the private aliases."""
    import torch
    from torch.distributed import distributed_c10d

    originals = {name: getattr(distributed, name) for name in (
        "all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor", "reduce_scatter", "all_to_all_single")}

    def observe(kind, input_, output, group, execute, **details):
        capture = active()
        if capture is None or not any(group is candidate for candidate in groups()):
            return execute()
        members = distributed.get_process_group_ranks(group)
        return capture.collective(kind, input_, output, members, execute, **details)

    @wraps(originals["all_reduce"])
    def all_reduce(tensor, op=distributed.ReduceOp.SUM, group=None, async_op=False):
        return observe("all_reduce", tensor, tensor, group,
            lambda: originals["all_reduce"](tensor, op=op, group=group, async_op=async_op),
            op=str(op).split(".")[-1], async_op=async_op)

    @wraps(originals["all_gather"])
    def all_gather(tensor_list, tensor, group=None, async_op=False):
        return observe("all_gather", tensor, lambda: torch.cat(tensor_list, dim=0), group,
            lambda: originals["all_gather"](tensor_list, tensor, group=group, async_op=async_op),
            async_op=async_op)

    @wraps(originals["all_gather_into_tensor"])
    def all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op=False):
        return observe("all_gather", input_tensor, output_tensor, group,
            lambda: originals["all_gather_into_tensor"](output_tensor, input_tensor, group=group, async_op=async_op),
            async_op=async_op)

    @wraps(originals["reduce_scatter_tensor"])
    def reduce_scatter_tensor(output, input, op=distributed.ReduceOp.SUM, group=None, async_op=False):
        return observe("reduce_scatter", input, output, group,
            lambda: originals["reduce_scatter_tensor"](output, input, op=op, group=group, async_op=async_op),
            op=str(op).split(".")[-1], async_op=async_op)

    @wraps(originals["reduce_scatter"])
    def reduce_scatter(output, input_list, op=distributed.ReduceOp.SUM, group=None, async_op=False):
        if active() is None or not any(group is candidate for candidate in groups()):
            return originals["reduce_scatter"](output, input_list, op=op, group=group, async_op=async_op)
        return observe("reduce_scatter", torch.cat(input_list, dim=0), output, group,
            lambda: originals["reduce_scatter"](output, input_list, op=op, group=group, async_op=async_op),
            input_splits=[value.size(0) for value in input_list],
            op=str(op).split(".")[-1], async_op=async_op)

    @wraps(originals["all_to_all_single"])
    def all_to_all_single(output, input, output_split_sizes=None, input_split_sizes=None, group=None, async_op=False):
        return observe("all_to_all", input, output, group,
            lambda: originals["all_to_all_single"](output, input, output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes, group=group, async_op=async_op),
            input_splits=input_split_sizes, output_splits=output_split_sizes, async_op=async_op)

    replacements = {"all_reduce": all_reduce, "all_gather": all_gather,
                    "all_gather_into_tensor": all_gather_into_tensor,
                    "reduce_scatter_tensor": reduce_scatter_tensor, "reduce_scatter": reduce_scatter,
                    "all_to_all_single": all_to_all_single}
    implementation_originals = {name: getattr(distributed_c10d, name) for name in replacements}
    for name, function in replacements.items():
        setattr(distributed, name, function)
        setattr(distributed_c10d, name, function)
    try:
        yield
    finally:
        for name, function in originals.items():
            setattr(distributed, name, function)
        for name, function in implementation_originals.items():
            setattr(distributed_c10d, name, function)


def qualify_parallel_collectives(directory, ranks, steps):
    """Stream every original send and verify independent assembly against the result."""
    import torch

    directory = Path(directory)
    report = {"scope": "CPU reconstruction of native TP2/EP2 operands; no fake or timing acceptance.",
              "ranks": list(ranks), "steps": steps, "checks": [], "passed": True}
    for step in range(steps):
        manifests = {rank: json.loads((directory / f"rank{rank}" / f"step{step}" / "collectives.json").read_text())
                     for rank in ranks}
        for rank, manifest in manifests.items():
            if (not manifest["completed"] or manifest["rank"] != rank or manifest["step"] != step
                    or not manifest["records"]):
                raise ValueError("Native parallel collective manifest is incomplete")
        indexes = {rank: {(tuple(row["members"]), row["group_ordinal"]): row for row in manifest["records"]}
                   for rank, manifest in manifests.items()}
        if any(len(indexes[rank]) != len(manifest["records"]) for rank, manifest in manifests.items()):
            raise ValueError("Native parallel collective repeats a group boundary")
        for rank, manifest in manifests.items():
            for ordinal, record in enumerate(manifest["records"]):
                if record["rank"] != rank or record["step"] != step or record["ordinal"] != ordinal:
                    raise ValueError("Native parallel collective rank/step/order differs")
                key = (tuple(record["members"]), record["group_ordinal"])
                peers = {peer: indexes[peer][key] for peer in record["members"]}
                inputs = {}
                reference = None
                for peer, metadata in peers.items():
                    for field in ("step", "group_ordinal", "kind", "op", "members"):
                        if metadata[field] != record[field]:
                            raise ValueError("Native peer collective metadata differs: " + field)
                    path = directory / f"rank{peer}" / f"step{step}" / f"collective{metadata['ordinal']}.pt"
                    if path.stat().st_size != metadata["bytes"]:
                        raise ValueError("Native operand file size changed")
                    payload = torch.load(path, map_location="cpu", weights_only=True)
                    for field in ("rank", "step", "ordinal", "group_ordinal", "kind", "op", "members"):
                        if payload[field] != metadata[field]:
                            raise ValueError("Native operand identity differs from its manifest: " + field)
                    if tensor_identity(payload["input"]) != metadata["input_identity"]:
                        raise ValueError("Native original send changed")
                    inputs[peer] = payload["input"]
                    if peer == rank:
                        reference = payload["output"]
                assembled = assemble_collective(record, inputs, peers)
                observed = tensor_identity(assembled)
                if tensor_identity(reference) != record["output_identity"]:
                    raise ValueError("Native collective result changed")
                exact = observed == record["output_identity"]
                report["checks"].append({"rank": rank, "step": step, "ordinal": ordinal,
                    "group_ordinal": record["group_ordinal"], "members": record["members"],
                    "kind": record["kind"], "input_only_output_exact": exact,
                    "input_bytes": sum(value.numel() * value.element_size() for value in inputs.values())})
                report["passed"] = report["passed"] and exact
    report["collective_count"] = len(report["checks"])
    report["operation_counts"] = dict(Counter(row["kind"] for row in report["checks"]))
    return report
