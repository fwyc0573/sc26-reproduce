"""Qualify the target audit through native CPU forward/backward and coalesced Gloo."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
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
    import pretrain_gpt as entry
    import megatron.core.pipeline_parallel.schedules as schedules
    import megatron.training.training as training
    import megatron.training.checkpointing as checkpointing
    from megatron.core import parallel_state
    from megatron.core.distributed import param_and_grad_buffer as buffers
    from megatron.core.optimizer.optimizer import ChainedOptimizer
    from megatron.core.optimizer.optimizer_config import OptimizerConfig
    from megatron.core.transformer.transformer_config import TransformerConfig
    import target_work_audit as audit_module
    from audit_old_dense_work import tensor_identity

    torch.distributed.init_process_group("gloo")
    rank = torch.distributed.get_rank()
    group = torch.distributed.group.WORLD
    initial_functions = (training.train_step, schedules.forward_step, schedules.backward_step,
                         entry.get_batch, torch.distributed.all_reduce, buffers._coalescing_manager)
    cases = []

    class Model(torch.nn.Module):
        share_embeddings_and_output_weights = False
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 1, bias=False)
            self.linear.weight.data.fill_(0.25)
            self.linear.weight.main_grad = torch.zeros_like(self.linear.weight)
            self.linear.weight.register_hook(lambda grad: self.linear.weight.main_grad.add_(grad))
            self.input_tensor = None
            self.buffers = [SimpleNamespace(buckets=[SimpleNamespace(gradient_scaling_factor=0.5)])]
            self.expert_parallel_buffers = []
        def set_input_tensor(self, tensors):
            self.input_tensor = tensors[0]
        def forward(self, values):
            return self.linear(values if self.input_tensor is None else self.input_tensor)

    class Optimizer:
        def __init__(self, model):
            self.child = torch.optim.Adam(model.parameters(), lr=0.1)
            self.optimizer = self.child
            self.config = OptimizerConfig(fp16=True, clip_grad=0.0)
            self.grad_scaler = SimpleNamespace(update=lambda found_inf: None)
            self.unscale_count = 0
            self.root_count = 0
        @property
        def param_groups(self):
            return self.child.param_groups
        @property
        def state(self):
            return self.child.state
        def state_dict(self):
            return self.child.state_dict()
        def get_loss_scale(self):
            return torch.tensor(1.0)
        def _unscale_main_grads_and_check_for_nan(self):
            self.unscale_count += 1
            return False
        def get_parameters(self):
            return [param for group_ in self.param_groups for param in group_["params"]]
        def prepare_grads(self):
            found_inf = self._unscale_main_grads_and_check_for_nan()
            self.grad_scaler.update(found_inf)
            for param in self.get_parameters():
                param.grad = param.main_grad.clone()
            return found_inf
        def get_grad_norm(self):
            return float(torch.linalg.vector_norm(torch.cat([param.grad.flatten() for param in self.get_parameters()])))
        def step_with_ready_grads(self):
            self.root_count += 1
            self.child.step()
            return True
        def step(self):
            self.root_count += 1
            found_inf = self._unscale_main_grads_and_check_for_nan()
            self.grad_scaler.update(found_inf)
            for group_ in self.param_groups:
                for param in group_["params"]:
                    param.grad = param.main_grad.clone()
            norm = float(torch.linalg.vector_norm(torch.cat([param.grad.flatten()
                for group_ in self.param_groups for param in group_["params"]])))
            self.child.step()
            return True, norm, None

    try:
        for stage in (0, 1):
            model = Model()
            child_optimizer = Optimizer(model)
            optimizer = ChainedOptimizer([child_optimizer])
            scheduler = torch.optim.lr_scheduler.StepLR(child_optimizer.child, step_size=1, gamma=0.9)
            config = TransformerConfig(num_layers=2, hidden_size=4, num_attention_heads=1,
                gradient_accumulation_fusion=False, deallocate_pipeline_outputs=False)
            config.grad_scale_func = lambda tensor: tensor
            expected_inputs = []
            expected_outputs = []
            def finalize(models, *args, **kwargs):
                tensor = model.linear.weight.main_grad
                tensor.mul_(0.5)
                expected_inputs.append(tensor_identity(tensor))
                with buffers._coalescing_manager(group):
                    torch.distributed.all_reduce(tensor, group=group)
                expected_outputs.append(tensor_identity(tensor))
            config.finalize_model_grads_func = finalize

            def get_batch(iterator, vp_stage=None):
                return [torch.ones(1, 4) * (rank + 1) if name == "tokens" else None
                        for name in entry.BATCH_KEYS]

            def forward_func(iterator, module):
                batch = entry.get_batch(iterator)
                values = batch[entry.BATCH_KEYS.index("tokens")]
                output = module(values)
                return output, lambda tensor: (tensor.sum(), {"lm loss": tensor.sum().detach()})

            def native_step(forward_step_func, data_iterator, model, optimizer, opt_param_scheduler,
                    config, forward_backward_func, iteration=None, pg_collection=None, p2p_communicator=None):
                optimizer.optimizer.zero_grad()
                model[0].linear.weight.main_grad.zero_()
                for microbatch in range(4):
                    input_tensor = None if stage == 0 else torch.ones(1, 4, requires_grad=True) * (rank + 1)
                    output, tokens = schedules.forward_step(forward_step_func, None, model[0], 4,
                        input_tensor, [], config, 1, current_microbatch=microbatch, is_last_stage=stage == 1)
                    gradient = torch.ones_like(output) if stage == 0 else None
                    schedules.backward_step(input_tensor, output, gradient, config)
                config.finalize_model_grads_func(model)
                optimizer.step()
                opt_param_scheduler.step()
                return "native_result"

            resolved = SimpleNamespace(rank=rank, tensor_model_parallel_size=1, pipeline_model_parallel_size=2,
                context_parallel_size=1, expert_model_parallel_size=1, overlap_grad_reduce=False,
                use_distributed_optimizer=False, fp16=True)
            destination = options.output_directory / f"stage{stage}"
            audit = audit_module.NativeWorkAudit(entry, destination)
            with ExitStack() as stack:
                stack.enter_context(patch.object(training, "train_step", native_step))
                stack.enter_context(patch.object(entry, "get_batch", get_batch))
                stack.enter_context(patch.object(audit_module, "get_args", lambda: resolved))
                stack.enter_context(patch.object(checkpointing, "get_run_config",
                    lambda: SimpleNamespace(rng=SimpleNamespace(data_parallel_random_init=False))))
                for name in ("get_tensor_model_parallel_group", "get_pipeline_model_parallel_group",
                             "get_data_parallel_group"):
                    stack.enter_context(patch.object(parallel_state, name, lambda *args, **kwargs: group))
                stack.enter_context(patch.object(torch.cuda, "get_rng_state", torch.get_rng_state))
                original_opt = optimizer.step
                original_unscale = child_optimizer._unscale_main_grads_and_check_for_nan
                original_update = child_optimizer.grad_scaler.update
                with audit.installed():
                    for iteration in range(2):
                        result = training.train_step(forward_func, None, [model], optimizer, scheduler,
                            config, None, iteration=iteration)
                        assert result == "native_result"
                assert training.train_step is native_step and entry.get_batch is get_batch
                assert optimizer.step == original_opt and config.finalize_model_grads_func is finalize
                assert child_optimizer._unscale_main_grads_and_check_for_nan == original_unscale
                assert child_optimizer.grad_scaler.update is original_update
            report = json.loads((destination / f"rank{rank}.json").read_text())
            assert report["execution_completed"] and report["optimizer_norms_finite"]
            initial = torch.load(report["initial_state"]["path"], map_location="cpu", weights_only=False)
            assert audit_module.state_identities(initial["rng_state"]) == report["initial_rng_state"]
            assert initial["rank"] == rank and len(initial["rng_state"]) == 1
            assert torch.equal(initial["model"][0]["linear.weight"], torch.full((1, 4), 0.25))
            assert initial["optimizer"]["state"] == {} and child_optimizer.root_count == child_optimizer.unscale_count == 2
            for ordinal, row in enumerate(report["steps"]):
                assert [row[key] for key in ("forward_count", "backward_count", "finalization_count", "optimizer_count")] == [4, 4, 1, 1]
                assert len(row["batches"]) == len(row["pipeline"]) == 4
                assert all(list(batch) == entry.BATCH_KEYS for batch in row["batches"])
                assert row["optimizer"]["unscale_calls_total"] == ordinal + 1
                assert row["optimizer"]["scaler_updates"] == [False] * (ordinal + 1)
                assert row["collective_count"] == 1
                capture = json.loads(Path(row["native_reduction_inputs"]).read_text())
                assert capture["completed"] and len(capture["records"]) == 1
                reduction = capture["records"][0]
                assert reduction["input_identity"] == expected_inputs[ordinal]
                assert reduction["output_identity"] == expected_outputs[ordinal]
                operand = torch.load(reduction["path"], weights_only=False)
                assert tensor_identity(operand["input"]) == expected_inputs[ordinal]
                for microbatch, boundary in enumerate(row["pipeline"]):
                    assert boundary["microbatch"] == microbatch
                    assert "num_tokens" in boundary and "input_gradient" in boundary
                    name = "activation" if stage == 1 else "grad"
                    value_key = "input" if stage == 1 else "output_gradient"
                    saved = torch.load(destination / "pipeline" /
                        f"{name}_to_rank{rank}_iter{ordinal}_mb{microbatch}.pt", weights_only=True)
                    assert tensor_identity(saved) == boundary[value_key]
            assert report["parameter_shapes"] != report["steps"][0]["model_weights_after_optimizer"]
            assert report["scheduler_initial_state"]["last_epoch"] == 0
            assert report["steps"][1]["scheduler_before_step"]["last_epoch"] == 1
            assert all(row["optimizer_state"]["state"]["0"]["step"]["shape"] == [] for row in report["steps"])
            cases.append({"stage": stage, "steps": 2, "rank": rank, "passed": True,
                "original_sends": 2, "completed_outputs": 2, "saved_pipeline_operands": 8,
                "initial_state_bytes": report["initial_state"]["bytes"]})
        assert initial_functions == (training.train_step, schedules.forward_step, schedules.backward_step,
            entry.get_batch, torch.distributed.all_reduce, buffers._coalescing_manager)
        root = Path(__file__).resolve().parent
        report = {"execution_completed": True, "passed": True, "rank": rank, "cases": cases,
            "scope": "Native CPU F/B/loss/ChainedOptimizer, coalesced Gloo2, batch/pipeline operands, initialization and state identities. "
                     "Training orchestration/child optimizer facade and CUDA RNG substitute are CPU seam fixtures; GPU/native optimizer/timing remain unqualified.",
            "python": sys.version, "torch": torch.__version__, "target_source": str(options.target_source),
            "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                (Path(__file__), root / "target_work_audit.py", root / "target_reduction_capture.py")}}
        with (options.output_directory / f"probe_rank{rank}.json").open("x") as stream:
            json.dump(report, stream, indent=2)
        print("TARGET_WORK_AUDIT_CPU_PASS", rank, len(cases), flush=True)
    finally:
        torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
