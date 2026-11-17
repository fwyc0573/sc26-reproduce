"""Exercise joint routing replay through the pinned native dispatcher on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.target_source.resolve()))
    import torch
    from megatron.core.transformer.moe import token_dispatcher as module
    import megatron.training as training_package
    import megatron.training.training as training
    from qualify_target_qwen_routing import dispatcher_metadata
    from target_qwen_routing_replay import replay_target_routing_inputs

    if not Path(module.__file__).resolve().is_relative_to(args.target_source.resolve()):
        raise ValueError("Probe must exercise the pinned native dispatcher")
    args.directory.mkdir(parents=True, exist_ok=False)
    qualification = args.directory / "original.json"
    qualification.write_text(json.dumps({"scope": "Declared synthetic CPU routing fixture"}))
    ready = {"passed": True, "execution_completed": True,
        "qualification_sha256": hashlib.sha256(qualification.read_bytes()).hexdigest(),
        "checks": [], "source_sha256": {str(Path(module.__file__)): hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()}}
    maps = []
    for rank in range(4):
        routing_map = torch.zeros(8, 32, dtype=torch.bool)
        for token in range(8):
            routing_map[token, (torch.arange(4) + token * 3 + rank * 5) % 32] = True
        maps.append(routing_map)
    counts = torch.cat([routing_map.sum(0).long() for routing_map in maps])
    for rank in range(4):
        experts = list(range((rank // 2) * 16, (rank // 2 + 1) * 16))
        metadata = dispatcher_metadata(module, maps[rank], counts,
            tp_size=2, ep_size=2, tp_rank=rank % 2, experts=experts)
        assert metadata["tokens_per_expert"] == torch.cat(maps)[:, experts].sum(0).tolist()
        for step in range(2):
            ready["checks"].append({"rank": rank, "step": step, "records": [
                {"ordinal": i, "layer": str(i), "microbatch": 0, "members": [0, 1, 2, 3],
                 "inputs": [routing_map.sum(0).long().tolist() for routing_map in maps], **metadata}
                for i in range(2)]})
    readiness = args.directory / "ready.json"
    readiness.write_text(json.dumps(ready))
    originals = (training.train_step, module.MoEAlltoAllTokenDispatcher.preprocess,
        module.gather_from_sequence_parallel_region)
    red = False
    with patch.object(module, "gather_from_sequence_parallel_region", return_value=torch.zeros_like(counts)):
        actual = dispatcher_metadata(module, maps[0], torch.zeros_like(counts),
            tp_size=2, ep_size=2, tp_rank=0, experts=list(range(16)))
        expected = ready["checks"][0]["records"][0]
        red = actual["output_splits"] != expected["output_splits"]
        assert red, "Unreconstructed native gather must reproduce the split mismatch"
    checks = 0
    for rank in range(4):
        experts = list(range((rank // 2) * 16, (rank // 2 + 1) * 16))

        def fixture():
            return SimpleNamespace(drop_and_pad=False,
                config=SimpleNamespace(moe_expert_capacity_factor=None,
                    moe_router_padding_for_quantization=False, moe_router_topk=4, moe_permute_fusion=False),
                num_experts=32, num_local_experts=16, ep_size=2, tp_size=2, tp_rank=rank % 2,
                local_expert_indices=experts, tp_ep_group=object(),
                _maybe_update_cuda_sync_point=lambda point: None,
                cuda_sync_point_priority={None: 0}, cuda_dtoh_point=None, cuda_sync_point=None)

        def step(failure=None):
            for ordinal in range(2):
                dispatcher = fixture()
                routing_map = maps[rank].clone()
                if failure == "local":
                    routing_map[0, 0] = not routing_map[0, 0]
                module.MoEAlltoAllTokenDispatcher.preprocess(dispatcher, routing_map)
                expected = next(row for row in ready["checks"] if row["rank"] == rank)["records"][ordinal]
                assert dispatcher.input_splits.tolist() == expected["input_splits"]
                assert dispatcher.output_splits.tolist() == expected["output_splits"]
            if failure == "native":
                raise RuntimeError("Injected native step failure")
            return rank

        def fake_gather(input_, **kwargs):
            return torch.zeros(input_.numel() * 4, dtype=input_.dtype)

        with patch.object(training, "train_step", step), \
                patch.object(training_package, "get_args", return_value=SimpleNamespace(rank=rank)), \
                patch.object(module, "gather_from_sequence_parallel_region", fake_gather), \
                patch.object(torch.distributed, "get_process_group_ranks", return_value=[0, 1, 2, 3]):
            before = (training.train_step, module.MoEAlltoAllTokenDispatcher.preprocess,
                module.gather_from_sequence_parallel_region)
            with replay_target_routing_inputs(readiness, qualification) as result:
                assert training.train_step() == rank
                assert training.train_step() == rank
            assert len(result) == 2
            checks += sum(len(row["checks"]) for row in result)
            for failure, exception, message in (("local", ValueError, "local routing counts differ"),
                    ("native", RuntimeError, "Injected native step failure")):
                try:
                    with replay_target_routing_inputs(readiness, qualification):
                        training.train_step(failure)
                except exception as error:
                    assert message in str(error)
                else:
                    raise AssertionError("Expected failure did not propagate: " + failure)
                assert (training.train_step, module.MoEAlltoAllTokenDispatcher.preprocess,
                    module.gather_from_sequence_parallel_region) == before
    assert (training.train_step, module.MoEAlltoAllTokenDispatcher.preprocess,
        module.gather_from_sequence_parallel_region) == originals
    report = {"passed": True, "execution_completed": True, "python": sys.version, "torch": torch.__version__,
        "native_dispatcher": module.__file__, "missing_gather_split_mismatch_reproduced": red,
        "logical_ranks": 4, "steps_per_rank": 2, "input_only_native_metadata_checks": checks,
        "changed_local_counts_rejected": True, "native_failure_propagated": True,
        "normal_and_exception_hooks_restored": True,
        "scope": "Synthetic CPU routing, allocation and synchronization fixtures; no original-input/GPU/state/timing acceptance."}
    report["source_sha256"] = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__), Path(module.__file__), Path(__file__).with_name("target_qwen_routing_replay.py"))}
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
