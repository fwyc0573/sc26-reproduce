"""Check native layout publication and operand identity against pinned imports on CPU."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    options = parser.parse_args()
    sys.path.insert(0, str(options.target_source.resolve()))
    import torch
    import pretrain_gpt
    import target_work_audit as audit
    from target_qwen_work_audit import NativeQwenWorkAudit
    from dense_reduction_replay import DenseReductionCapture
    from target_timing_cases import get_case
    from run_target_overlap_operands import inspect_rank

    assert Path(pretrain_gpt.__file__).is_relative_to(options.target_source)
    options.output_directory.mkdir(parents=True, exist_ok=False)
    parameter = torch.nn.Parameter(torch.ones(3, dtype=torch.float16))
    gradient = torch.ones(4)
    bucket = SimpleNamespace(params_list=[parameter], grad_data=gradient, bucket_id=2, offset=8, numel_unpadded=3)
    buffer = SimpleNamespace(param_dtype=parameter.dtype, data_parallel_group=object(), buckets=[bucket])
    model = torch.nn.Linear(3, 1, bias=False)
    model.weight = parameter
    wrapper = SimpleNamespace(buffers=[buffer], expert_parallel_buffers=[], module=model)
    with patch.object(audit, "unwrap_model", lambda chunks: [chunk.module for chunk in chunks]):
        layout, by_tensor = audit.gradient_bucket_layout([wrapper], SimpleNamespace(get_process_group_ranks=lambda group: [0, 1]))
    assert by_tensor[id(gradient)] is layout[0]
    assert layout[0]["param_dtype"] == "torch.float16" and layout[0]["grad_dtype"] == "torch.float32"
    assert layout[0]["bucket_numel"] == 4 and layout[0]["bucket_numel_unpadded"] == 3
    recorder = DenseReductionCapture(options.output_directory / "reductions", 0, 0)
    recorder.ddp_bucket_by_tensor = by_tensor
    recorder.all_reduce(gradient, "SUM", [0, 1], lambda: None)
    recorder.all_reduce(gradient.clone(), "SUM", [0, 1], lambda: None)
    assert recorder.records[0]["ddp_bucket_metadata"] == layout[0]
    assert recorder.records[1]["ddp_bucket"] is False
    try:
        recorder.all_reduce(gradient, "SUM", [0, 2], lambda: None)
    except ValueError as error:
        assert "group differs" in str(error)
    else:
        raise AssertionError("Accepted wrong native bucket participants")

    case = get_case("expert_replicas_overlap")
    instance = NativeQwenWorkAudit(None, options.output_directory, overlap_case=case)
    assert instance.overlap_case is case and instance.allow_overlap
    resolved = SimpleNamespace(num_experts=32, moe_router_topk=4, bf16=True,
        world_size=8, tensor_model_parallel_size=1, pipeline_model_parallel_size=2,
        expert_model_parallel_size=2, context_parallel_size=1, global_batch_size=32,
        overlap_grad_reduce=True, ddp_bucket_size=40_000_000, use_distributed_optimizer=False)
    instance.validate_configuration(resolved)
    assert instance.report["case"] == case.name
    try:
        NativeQwenWorkAudit(None, options.output_directory).validate_configuration(resolved)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted overlap without a registered case")

    # Synthetic CPU reports test publication validation, never qualify GPU layouts.
    case = get_case("dense_overlap")
    directory = options.output_directory / "fixture"
    destination = directory / "samples/audit"
    destination.mkdir(parents=True)
    initial = destination / "initial.pt"
    initial.write_bytes(b"cpu fixture")
    report = {"logical_rank": 0, "case": case.name, "execution_completed": True,
        "optimizer_norms_finite": True, "parameter_shapes": [{"name": "weight"}], "initial_rng_state": [1],
        "initial_state": {"path": str(initial), "bytes": initial.stat().st_size},
        "overlap_grad_reduce": True, "ddp_bucket_size": case.bucket_size,
        "bucket_layout_source": "native_grad_data_tensor_identity", "bucket_layout": layout, "steps": []}
    for ordinal in range(15):
        manifest = destination / f"reductions{ordinal}.json"
        reduction = dict(recorder.records[0], step=ordinal)
        manifest.write_text(json.dumps({"completed": True, "rank": 0, "step": ordinal, "records": [reduction]}))
        step = {"forward_count": 4, "backward_count": 4, "finalization_count": 1, "optimizer_count": 1,
            "optimizer": {"update_successful": True, "grad_norm_finite": True,
                "unscale_calls_total": ordinal + 1, "scaler_updates": [False] * (ordinal + 1)},
            "native_reduction_inputs": str(manifest), "collective_count": 1, "ddp_bucket_collectives": 1,
            "pipeline": [{"microbatch": index, "output": {"shape": [1]}, "input": None,
                          "output_gradient": None} for index in range(4)], "batches": [1] * 4}
        step.update({field: [1] for field in ("pre_dp_grads", "post_dp_grads", "grads_before_optimizer",
            "optimizer_state", "model_weights_after_optimizer", "rng_before_step", "rng_after_step")})
        report["steps"].append(step)
    path = destination / "rank0.json"
    path.write_text(json.dumps(report))
    rank = inspect_rank(case, directory, 0)
    assert len(rank["steps"]) == 15 and rank["bucket_layout"] == layout
    business = {"case": case.name, "execution_completed": True, "qualified_native_operands": True, "ranks": [rank]}
    try:
        case.bucket_layout(0)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted layout without native publication")
    assert case.bucket_layout(0, business) == layout
    path.write_text(path.read_text() + "\n")
    try:
        case.bucket_layout(0, business)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted altered rank publication")
    path.write_text(json.dumps(report))
    manifest = Path(report["steps"][0]["native_reduction_inputs"])
    original = json.loads(manifest.read_text())
    for records in ([], original["records"] * 2):
        manifest.write_text(json.dumps(dict(original, records=records)))
        try:
            inspect_rank(case, directory, 0)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted missing/duplicate bucket operands")
    print("TARGET_OVERLAP_OPERANDS_CPU_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
