"""Exercise asynchronous CMD ranges before qualifying the training compute oracle."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-size", type=int, required=True)
    parser.add_argument("--launches", type=int, required=True)
    parser.add_argument("--sleep-cycles", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))

    import torch

    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location("oracle_cmd", root / "megatron/profiler/cmd.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    CMD = module.CMD
    trace_args = SimpleNamespace(
        do_trace=False,
        trace_kernel_ground_truth=True,
        trace_kernel_ground_truth_phase=True,
        trace_kernel_ground_truth_prefix="cmd_trace",
        trace_kernel_boundary_sync_mode="none",
    )
    trace = {}
    batch_ids = {"forward_step": -1, "backward_step": -1, "optimizer_step": -1}
    left = torch.ones((args.matrix_size, args.matrix_size), device="cuda", dtype=torch.float16)
    right = torch.ones_like(left)
    primary_output = torch.empty_like(left)
    auxiliary_output = torch.empty_like(left)
    auxiliary = torch.cuda.Stream()
    torch.mm(left, right, out=primary_output)
    torch.cuda.synchronize()

    def command(name, iteration):
        return CMD(
            rank_id=0, mg_state=name, name_cmd=name,
            use_cuda=True, stage_operations_trace_dict=trace,
            micro_batch_ids_dict=batch_ids, stage_id=0,
            simu_start=True, trace_start=1, current_iter=iteration,
            args=trace_args,
        )

    torch.cuda.nvtx.range_push("fidelity_oracle_probe|rank=0|iter=0")
    for name in batch_ids:
        cmd = command(name, 0)
        CMD.set_current_cmd(cmd)
        with cmd:
            with cmd.phase_range("compute"):
                for _ in range(args.launches):
                    torch.mm(left, right, out=primary_output)
                with torch.cuda.stream(auxiliary):
                    # The diagnostic delay makes launch/execution boundary spill observable.
                    torch.cuda._sleep(args.sleep_cycles)
                    torch.mm(left, right, out=auxiliary_output)
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    report = {
        "scope": "Asynchronous attribution diagnostic; not a model accuracy result.",
        "python": sys.version,
        "executable": sys.executable,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "matrix_size": args.matrix_size,
        "launches_per_phase": args.launches + 2,
        "sleep_cycles": args.sleep_cycles,
        "phases": list(batch_ids),
        "trace_records": trace,
        "current_cmd_cleared": CMD.get_current_cmd() is None,
        "outputs_exact": bool(
            torch.equal(primary_output, torch.full_like(primary_output, args.matrix_size))
            and torch.equal(auxiliary_output, torch.full_like(auxiliary_output, args.matrix_size))
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    assert report["outputs_exact"] and report["current_cmd_cleared"] and not trace, report
    print("NSYS_ORACLE_WORKLOAD_PASS", flush=True)


if __name__ == "__main__":
    main()
