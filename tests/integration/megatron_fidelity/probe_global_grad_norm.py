"""Compare the actual model-parallel clipping function with Torch's full-vector reference."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gradients", type=json.loads, required=True)
    parser.add_argument("--clip-grad", type=float, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--observe-only", action="store_true")
    args = parser.parse_args()
    args.output_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    import torch
    from megatron.core.optimizer.clip_grads import clip_grad_norm_fp32

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.distributed.init_process_group("nccl")
    assert len(args.gradients) == torch.distributed.get_world_size()
    complete = torch.nn.Parameter(torch.zeros(sum(len(row) for row in args.gradients)))
    complete.grad = torch.tensor([value for row in args.gradients for value in row], dtype=torch.float32)
    expected_norm = float(torch.nn.utils.clip_grad_norm_(complete, args.clip_grad))
    offset = sum(len(row) for row in args.gradients[:rank])
    expected_gradient = complete.grad[offset:offset + len(args.gradients[rank])]
    parameter = torch.nn.Parameter(torch.zeros(len(args.gradients[rank]), device="cuda"))
    parameter.grad = torch.tensor(args.gradients[rank], device="cuda", dtype=torch.float32)
    actual_norm = clip_grad_norm_fp32([parameter], [parameter.grad], args.clip_grad,
                                      model_parallel_group=torch.distributed.group.WORLD)
    actual_gradient = parameter.grad.cpu()
    passed = actual_norm == expected_norm and torch.allclose(actual_gradient, expected_gradient)
    report = {"scope": "Actual distributed gradient norm correctness; not timing acceptance.",
              "rank": rank, "python": __import__("sys").version, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(), "input_gradients": args.gradients,
              "clip_grad": args.clip_grad, "expected_norm": expected_norm, "actual_norm": actual_norm,
              "absolute_error": abs(actual_norm - expected_norm),
              "relative_error": abs(actual_norm - expected_norm) / abs(expected_norm) if expected_norm else None,
              "expected_gradient": expected_gradient.tolist(), "actual_gradient": actual_gradient.tolist(),
              "pass": passed, "observe_only": args.observe_only}
    args.output_directory.mkdir(parents=True, exist_ok=True)
    (args.output_directory / f"rank{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    torch.distributed.destroy_process_group()
    return 0 if passed or args.observe_only else 1


if __name__ == "__main__":
    raise SystemExit(main())
