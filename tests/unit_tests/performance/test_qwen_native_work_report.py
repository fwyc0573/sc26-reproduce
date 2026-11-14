"""Preserve native audit identity when parallel collective manifests are captured."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "integration/megatron_fidelity"
sys.path.insert(0, str(SCRIPTS))
import run_old_qwen_native_work as native


@pytest.mark.parametrize("parallel_capture", [False, True])
def test_native_report_keeps_rank_audit_path_with_collective_capture(tmp_path, monkeypatch, parallel_capture):
    cloud = tmp_path / "native"
    reductions = cloud / "collectives"
    outputs = cloud / "reduced"
    parallel = cloud / "parallel"
    commands = tmp_path / "commands.json"
    commands.write_text(json.dumps({"cases": [{"case": "tensor_parallel", "world_size": 1,
        "microbatches": 1, "expected_options": {"--tensor-model-parallel-size": "2",
        "--expert-model-parallel-size": "2"}, "resolved_argv": ["pretrain_llama.py",
        "--train-iters", "2", "--lr-decay-iters", "2", "--trace-start", "2", "--do-trace", "False"]}]}))
    report = tmp_path / "work.json"
    argv = ["native.py", "--native-command-report", str(commands), "--cloud-directory", str(cloud),
        "--local-report", str(report), "--cases", "tensor_parallel", "--warmup-steps", "1",
        "--measured-steps", "1", "--reduction-input-directory", str(reductions),
        "--reduction-output-directory", str(outputs)]
    if parallel_capture:
        argv.extend(["--parallel-input-directory", str(parallel)])
    monkeypatch.setattr(sys, "argv", argv)
    relative_to = Path.relative_to

    def allow_fixture_cloud(path, other):
        if path == cloud or cloud in path.parents:
            return relative_to(path, tmp_path)
        return relative_to(path, other)

    monkeypatch.setattr(Path, "relative_to", allow_fixture_cloud)
    import torch

    monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 18, 6))
    monkeypatch.setattr(native.subprocess, "check_output", lambda *args, **kwargs: "fixture GPU")

    def capture(command, **kwargs):
        audit_path = cloud / "tensor_parallel/audit/rank0.json"
        audit_path.parent.mkdir(parents=True)
        snapshot = cloud / "snapshot.pt"
        snapshot.write_bytes(b"snapshot")
        step = {"forward_count": 1, "backward_count": 1, "backward_deterministic_modes": [False],
            "finalization_count": 1, "optimizer_count": 1, "optimizer": {
                "update_successful": True, "grad_norm_finite": True}, "optimizer_state": {"state": True},
            "moe": [{}], "native_moe_snapshot": {"record_count": 1, "backward_record_count": 1,
                "path": str(snapshot)}}
        audit_path.write_text(json.dumps({"execution_completed": True, "logical_rank": 0,
            "deterministic_backward": False, "source_sha256": {}, "steps": [step, step]}))
        for ordinal in range(2):
            output_path = outputs / f"step{ordinal}.pt"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"output")
            for directory in [reductions] + ([parallel] if parallel_capture else []):
                path = directory / "tensor_parallel/rank0" / f"step{ordinal}/collectives.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"completed": True, "rank": 0, "step": ordinal,
                    "records": [{"output_path": str(output_path), "output_bytes": output_path.stat().st_size}]}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(native.subprocess, "run", capture)
    assert native.main() == 0
    result = json.loads(report.read_text())
    rank = result["commands"][0]["ranks"][0]
    assert rank["raw_audit"] == str(cloud / "tensor_parallel/audit/rank0.json")
    assert len(rank["parallel_collectives"]) == (2 if parallel_capture else 0)
    assert len(rank["reduction_collectives"]) == 2
    assert json.loads(Path(rank["raw_audit"]).read_text())["execution_completed"]
