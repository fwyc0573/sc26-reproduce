"""Exercise the production fake finalization scope instead of inferred host intervals."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("finalization_cmd", ROOT / "megatron/profiler/cmd.py")
cmd_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmd_module)
CMD = cmd_module.CMD


@pytest.mark.parametrize("trace,nvtx", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("semantics", [None, "metadata_placeholder"])
def test_fake_finalization_calls_the_model_in_all_observation_modes(trace, nvtx, semantics):
    tree = ast.parse((ROOT / "megatron/training/training.py").read_text())
    scope = next(node for node in ast.walk(tree) if isinstance(node, ast.With)
                 and isinstance(node.items[0].context_expr, ast.Name)
                 and node.items[0].context_expr.id == "dp_allreduce_cmd")
    args = SimpleNamespace(do_trace=trace, trace_kernel_ground_truth=nvtx,
                           trace_kernel_ground_truth_phase=nvtx, is_scaling_mode=True)
    cmd = CMD(0, "finalize", "dp_allreduce", use_cuda=False, args=args,
              simu_start=True, trace_start=0, current_iter=0, micro_batch_ids_dict={"dp_allreduce": -1},
              stage_operations_trace_dict={}, op_semantics=semantics, group_kind="dp")
    chunk = SimpleNamespace(finish_grad_sync=mock.Mock())
    namespace = {"model": [chunk], "dp_allreduce_cmd": cmd}
    with mock.patch.object(torch.cuda, "synchronize"), mock.patch.object(
        cmd_module.nvtx, "range_push"
    ), mock.patch.object(cmd_module.nvtx, "range_pop"):
        exec(compile(ast.Module(body=[scope], type_ignores=[]), str(ROOT), "exec"), namespace)
    chunk.finish_grad_sync.assert_called_once_with()
    if trace:
        assert cmd.finalize_base_duration_ms == cmd.duration
        assert len(cmd.stage_operations_trace_dict[0]) == 1
    else:
        assert cmd.stage_operations_trace_dict == {}
        assert cmd.finalize_base_duration_ms is None
