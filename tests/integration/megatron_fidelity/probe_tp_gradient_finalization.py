"""Verify local gradient finalization and logical TP communication metadata on one GPU."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=int, required=True)
    parser.add_argument("--gradient-buffers", type=int, required=True)
    parser.add_argument("--fake-tp", type=int, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options = parser.parse_args()
    if options.gradient_buffers < 2:
        raise ValueError("The flatten/copy probe requires at least two separate gradient buffers")
    options.cloud_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    import torch
    import megatron.training as training
    from megatron.core import parallel_state
    from megatron.core.distributed.finalize_model_grads import _allreduce_layernorm_grads
    from megatron.profiler.cmd import CMD

    torch.distributed.init_process_group("nccl")
    parallel_state.initialize_model_parallel()
    args = SimpleNamespace(is_scaling_mode=True, fake_tp=options.fake_tp, tp_rank=0,
        fake_current_rank_id=options.rank, pp_rank=options.stage, simu_rank=0, simu_stage_id=0,
        stage_operations_trace={}, simu_micro_batch_ids={"tp_allreduce": -1},
        simu_start=True, trace_start=0, current_iter=0, do_trace=True,
        trace_subop_sync_mode="event", trace_cmd_sync_mode="event",
        trace_kernel_ground_truth=True, trace_kernel_ground_truth_phase=True,
        trace_kernel_boundary_sync_mode="none")
    chunk = torch.nn.Module()
    expected = []
    for index in range(options.gradient_buffers):
        parameter = torch.nn.Parameter(torch.zeros(options.elements, device="cuda"))
        parameter.sequence_parallel = True
        parameter.main_grad = torch.arange(options.elements, device="cuda", dtype=torch.float32) + index
        expected.append(parameter.main_grad.clone())
        chunk.register_parameter("weight" + str(index), parameter)
    config = SimpleNamespace(sequence_parallel=True, qk_layernorm=False)
    with mock.patch.object(training, "get_args", return_value=args), mock.patch.object(
        torch.distributed, "all_reduce", side_effect=AssertionError("Fake finalization must bypass physical communication")
    ):
        _allreduce_layernorm_grads([chunk], config, args)
    torch.cuda.synchronize()
    commands = args.stage_operations_trace[options.rank]
    if len(commands) != 1 or len(args.stage_operations_trace) != 1:
        raise ValueError("Finalization did not record exactly one logical-rank command")
    line = commands[0]
    gradient_exact = all(torch.equal(parameter.main_grad, value)
                         for parameter, value in zip(chunk.parameters(), expected))
    if (not gradient_exact or ":tp_allreduce(" not in line
            or line.count("comm_func=allreduce") != 1 or "group=tp" not in line
            or "stage_id=" + str(options.stage) not in line):
        raise ValueError("Finalization values, rank identity, stage or communication metadata differ")
    report = {"passed": True, "scope": "Actual GPU local finalization and metadata only; complete-model state/timing remains pending.",
        "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(), "nvidia_smi": subprocess.check_output(["nvidia-smi", "-L"], text=True),
        "physical_world_size": torch.distributed.get_world_size(), "fake_tp": options.fake_tp,
        "rank": options.rank, "stage": options.stage, "elements": options.elements,
        "gradient_buffers": options.gradient_buffers, "gradient_exact": gradient_exact, "commands": commands}
    options.cloud_directory.mkdir(parents=True, exist_ok=False)
    for destination in (options.cloud_directory / "tp_finalization.json", options.local_report):
        with destination.open("x") as output:
            output.write(json.dumps(report, indent=2) + "\n")
    print("TP_GRADIENT_FINALIZATION", json.dumps(report), flush=True)
    parallel_state.destroy_model_parallel()
    torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
