"""Check late-root NVTX provenance against the pinned native backward on CPU."""

import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    target = options.target_source.resolve()
    sys.path.insert(0, str(target))
    import torch
    import megatron.core.pipeline_parallel.schedules as schedules

    root = Path(__file__).resolve().parents[3]
    capture_module = load("late_root_capture", root / "megatron/profiler/core020_capture.py")
    cmd_module = load("late_root_cmd", root / "megatron/profiler/cmd.py")
    original_backward = schedules.backward_step
    assert Path(inspect.getsourcefile(original_backward)).resolve().is_relative_to(target)
    cases = []
    for mode in ("off", "nvtx"):
        for deallocate in (False, True):
            capture = capture_module.CoarseCapture(cmd_module.CMD, 0, mode)
            capture.rank = 2
            capture.stage = 1
            capture.state = "steady"
            capture.microbatches = 1
            capture.warmup_microbatches = 0
            capture.current = dict(ordinal=0, backward_count=0, commands=[])
            active = []
            pushed = []
            popped = []
            observations = []
            scaled_outputs = []

            def push(label):
                active.append(label)
                pushed.append(label)

            def pop():
                popped.append(active.pop())

            def checked_engine(function):
                signature = inspect.signature(function)
                output_name = next(iter(signature.parameters))

                @wraps(function)
                def checked(*args, **kwargs):
                    output = signature.bind(*args, **kwargs).arguments[output_name]
                    tensors = output if isinstance(output, (tuple, list)) else [output]
                    nodes = [tensor.grad_fn for tensor in tensors if tensor.grad_fn is not None]
                    visited = set()
                    handles = []
                    try:
                        while nodes:
                            node = nodes.pop()
                            if node in visited:
                                continue
                            visited.add(node)
                            name = node.name()

                            def check_node(gradients, name=name):
                                labels = [label for label in active if "autograd_node=" + name in label]
                                assert bool(labels) == (mode == "nvtx")
                                if labels:
                                    assert len(labels) == 2
                                    assert all("|op=backward_step|" in label for label in labels)
                                    assert sum("|phase=compute" in label for label in labels) == 1
                                observations.append(dict(node=name, labels=labels))

                            handles.append(node.register_prehook(check_node))
                            nodes.extend(parent for parent, _ in node.next_functions if parent is not None)
                        return function(*args, **kwargs)
                    finally:
                        for handle in handles:
                            handle.remove()
                return checked

            def scale_loss(output):
                scaled = torch.tensor([8.0]) * output
                scaled_outputs.append(scaled)
                return scaled

            value = torch.tensor([2.0, 3.0], requires_grad=True)
            loss = value.square().sum()
            config = SimpleNamespace(timers=None, grad_scale_func=scale_loss,
                deallocate_pipeline_outputs=deallocate)
            with ExitStack() as stack:
                stack.enter_context(patch.object(cmd_module.nvtx, "range_push", push))
                stack.enter_context(patch.object(cmd_module.nvtx, "range_pop", pop))
                event = stack.enter_context(patch.object(torch.cuda, "Event"))
                sync = stack.enter_context(patch.object(torch.cuda, "synchronize"))
                for module, name in ((torch.autograd, "backward"), (schedules, "custom_backward")):
                    stack.enter_context(patch.object(module, name, checked_engine(getattr(module, name))))
                with capture.installed(SimpleNamespace()):
                    result = schedules.backward_step(value, loss, None, config)
                event.assert_not_called()
                sync.assert_not_called()
            assert result is value.grad
            assert torch.equal(value.grad, torch.tensor([32.0, 48.0]))
            assert config.grad_scale_func is scale_loss
            assert len(scaled_outputs) == 1
            assert len(observations) == 4
            assert observations[0]["node"] == "MulBackward0"
            assert active == [] and len(pushed) == len(popped)
            assert schedules.backward_step is original_backward
            assert cmd_module.CMD.get_current_cmd() is None
            cases.append(dict(mode=mode, deallocate=deallocate, actual_input_gradients=value.grad.tolist(),
                observations=observations, pushes=len(pushed), pops=len(popped)))
    paths = [Path(__file__), root / "megatron/profiler/core020_capture.py",
        root / "megatron/profiler/cmd.py", target / "megatron/core/pipeline_parallel/schedules.py"]
    report = dict(execution_completed=True, python=sys.version, torch=torch.__version__, cases=cases,
        source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        scope="Pinned native CPU backward and NVTX push/pop evidence only; no CUDA attribution or timing claim.")
    with options.output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print("TARGET_LATE_ROOT_PROVENANCE_PASS", len(cases), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
