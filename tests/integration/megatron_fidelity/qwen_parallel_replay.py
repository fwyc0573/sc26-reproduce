"""Reconstruct qualified TP2/EP2 results after checking the current local send."""

from collections import Counter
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
                        or len(group) != 2 or peer not in group or record["group_ordinal"] != counts[group]):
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
        peers = {peer: self.indexes[peer][key] for peer in group}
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
