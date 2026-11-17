"""Reconstruct the joint TP/EP gather from original per-rank routing counts."""

from contextlib import contextmanager
from functools import wraps
import hashlib
import json
from pathlib import Path
from unittest.mock import patch


class RoutingCountReplay:
    """Check each current local count before assembling qualified peer inputs."""

    def __init__(self, records, rank):
        self.records = records
        self.rank = rank
        self.ordinal = 0
        self.checks = []

    def gather(self, record, local, members):
        import torch

        if list(members) != record["members"] or self.rank not in members:
            raise ValueError("Fake routing-count group differs from native")
        values = [torch.tensor(value, dtype=torch.int64) for value in record["inputs"]]
        expected = values[list(members).index(self.rank)]
        if local.dtype != expected.dtype or not torch.equal(local.detach().cpu(), expected):
            raise ValueError("Fake local routing counts differ from native; replay refused")
        values[list(members).index(self.rank)] = local.detach().cpu()
        return torch.cat(values).to(device=local.device)

    def finish(self):
        if self.ordinal != len(self.records):
            raise ValueError("Fake did not consume every qualified routing-count gather")
        return self.checks


@contextmanager
def replay_target_routing_inputs(readiness, qualification):
    """Keep native dispatcher arithmetic and fake transport while filling the missing gather."""
    import torch
    from megatron.core.transformer.moe import token_dispatcher
    from megatron.training import get_args
    import megatron.training.training as training

    ready = json.loads(Path(readiness).read_text())
    if not (ready["passed"] and ready["execution_completed"]
            and ready["qualification_sha256"] == hashlib.sha256(Path(qualification).read_bytes()).hexdigest()):
        raise ValueError("Complete source-bound routing-input qualification is required")
    for name, expected in ready["source_sha256"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError("Qualified routing reconstruction source changed: " + name)
    original_step = training.train_step
    original_preprocess = token_dispatcher.MoEAlltoAllTokenDispatcher.preprocess
    original_gather = token_dispatcher.gather_from_sequence_parallel_region
    active = None
    current = None
    gathered = False
    step = 0
    results = []

    @wraps(original_gather)
    def gather(input_, *args, **kwargs):
        nonlocal gathered
        if current is None:
            return original_gather(input_, *args, **kwargs)
        if gathered:
            raise ValueError("Native dispatcher issued a repeated routing-count gather")
        members = torch.distributed.get_process_group_ranks(kwargs["group"])
        value = active.gather(current, input_, members)
        output = original_gather(input_, *args, **kwargs)
        if output.shape != value.shape or output.dtype != value.dtype:
            raise ValueError("Fake routing-count receive layout differs from native")
        with torch.no_grad():
            output.copy_(value)
        gathered = True
        return output

    @wraps(original_preprocess)
    def preprocess(dispatcher, routing_map):
        nonlocal current, gathered
        if active is None:
            return original_preprocess(dispatcher, routing_map)
        if active.ordinal >= len(active.records):
            raise ValueError("Fake issued an unqualified routing-count gather")
        current = active.records[active.ordinal]
        gathered = False
        try:
            tokens = original_preprocess(dispatcher, routing_map)
            if not gathered:
                raise ValueError("Native dispatcher did not issue its qualified routing-count gather")
            actual = {"input_splits": dispatcher.input_splits.detach().cpu().tolist(),
                "output_splits": dispatcher.output_splits.detach().cpu().tolist(),
                "output_splits_tp": dispatcher.output_splits_tp.detach().cpu().tolist(),
                "tokens_per_expert": tokens.detach().cpu().tolist()}
            if any(actual[name] != current[name] for name in actual):
                raise ValueError("Fake native dispatcher metadata differs from original routing inputs")
            active.checks.append({"ordinal": active.ordinal, "layer": current["layer"],
                "microbatch": current["microbatch"], "local_counts_exact": True,
                "input_only_gather_exact": True, "native_metadata_exact": True})
            active.ordinal += 1
            return tokens
        finally:
            current = None

    @wraps(original_step)
    def train_step(*args, **kwargs):
        nonlocal active, step
        rank = get_args().rank
        rows = [row for row in ready["checks"] if row["rank"] == rank and row["step"] == step]
        if len(rows) != 1:
            raise ValueError("Routing qualification does not cover the current rank and step")
        active = RoutingCountReplay(rows[0]["records"], rank)
        try:
            value = original_step(*args, **kwargs)
            results.append({"step": step, "checks": active.finish()})
            step += 1
            return value
        finally:
            active = None

    with patch.object(training, "train_step", train_step), \
            patch.object(token_dispatcher.MoEAlltoAllTokenDispatcher, "preprocess", preprocess), \
            patch.object(token_dispatcher, "gather_from_sequence_parallel_region", gather):
        yield results
