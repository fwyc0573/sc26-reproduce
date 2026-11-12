"""Verify autograd NVTX sequence provenance for CUDA launches on other CPU threads."""

import argparse
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-size", type=int, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--node-provenance", action="store_true")
    options = parser.parse_args()
    options.output.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    import torch

    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location("autograd_probe_cmd", root / "megatron/profiler/cmd.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    CMD = module.CMD
    args = SimpleNamespace(do_trace=False, trace_kernel_ground_truth=True,
        trace_kernel_ground_truth_phase=True, trace_kernel_ground_truth_prefix="cmd_trace",
        trace_kernel_boundary_sync_mode="none")
    left = torch.ones(options.matrix_size, options.matrix_size, device="cuda", requires_grad=True)
    right = torch.ones_like(left, requires_grad=True)
    trace = {}
    batches = {"forward_step": -1, "backward_step": -1}
    reports = []
    for sample in range(-1, options.samples):
        left.grad = right.grad = None
        torch.cuda.synchronize()
        context = torch.autograd.profiler.emit_nvtx() if sample >= 0 else nullcontext()
        with context:
            step_range = torch.cuda.nvtx.range_start(f"autograd_sequence_probe|sample={sample}")
            for op in batches:
                cmd = CMD(rank_id=0, mg_state="steady", name_cmd=op, use_cuda=True,
                    stage_operations_trace_dict=trace, micro_batch_ids_dict=batches,
                    stage_id=0, simu_start=sample >= 0, trace_start=1,
                    current_iter=sample, args=args)
                CMD.set_current_cmd(cmd)
                with cmd:
                    with cmd.phase_range("compute"):
                        if op == "forward_step":
                            loss = torch.mm(left, right).square().mean()
                        else:
                            provenance = cmd.autograd_provenance(loss) if options.node_provenance else nullcontext()
                            with provenance:
                                torch.autograd.backward(loss)
            torch.cuda.nvtx.range_end(step_range)
        torch.cuda.synchronize()
        expected = 2.0
        assert torch.equal(left.grad, torch.full_like(left.grad, expected))
        assert torch.equal(right.grad, torch.full_like(right.grad, expected))
        reports.append({"sample": sample, "expected_grad": expected,
                        "actual_grad": float(left.grad[0, 0]), "gradient_exact": True})
    assert not trace
    options.output.write_text(json.dumps({
        "scope": "Autograd launch-provenance diagnostic; not model timing acceptance.",
        "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "node_provenance": options.node_provenance, "matrix_size": options.matrix_size,
        "samples": reports, "trace_records": trace,
    }, indent=2) + "\n")
    print("AUTOGRAD_SEQUENCE_PROBE_PASS", flush=True)


if __name__ == "__main__":
    main()
