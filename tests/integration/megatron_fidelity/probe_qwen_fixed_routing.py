"""Compare native and fake fixed-routing generation at retained Qwen dimensions."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-command-report", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--worker-mode", choices=("native", "fake"))
    parser.add_argument("--tp-rank", type=int)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    output = options.output_directory.resolve()
    output.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    case = next(item for item in json.loads(options.native_command_report.read_text())["cases"]
                if item["case"] == options.case)
    argv = case["resolved_argv"]

    def value(flag, cast=int):
        return cast(argv[argv.index(flag) + 1])

    dimensions = {"tp": value("--tensor-model-parallel-size"),
                  "ep": value("--expert-model-parallel-size"), "sequence": value("--seq-length"),
                  "micro_batch_size": value("--micro-batch-size"), "hidden_size": value("--hidden-size"),
                  "experts": value("--num-experts"), "topk": value("--moe-router-topk")}
    tp = dimensions["tp"]
    if options.worker_mode is None:
        commands = []
        for mode, rank in [("native", None), *[("fake", rank) for rank in range(tp)]]:
            world_size = tp if mode == "native" else 1
            command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                       "--nproc-per-node", str(world_size), str(Path(__file__).resolve()),
                       "--native-command-report", str(options.native_command_report.resolve()),
                       "--case", options.case, "--seed", str(options.seed), "--output-directory", str(output),
                       "--local-report", str(options.local_report.resolve()), "--worker-mode", mode]
            if rank is not None:
                command.extend(["--tp-rank", str(rank)])
            commands.append({"mode": mode, "tp_rank": rank, "world_size": world_size, "command": command})
        report = {"scope": "Fixed-routing generation diagnostic; not full Qwen state or timing acceptance.",
                  "dimensions": dimensions, "commands": commands}
        if options.dry_run:
            print(json.dumps(report, indent=2))
            return 0
        output.mkdir(parents=True, exist_ok=False)
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
        env = dict(os.environ, CUDA_DEVICE_MAX_CONNECTIONS="1")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        for item in commands:
            tag = item["mode"] + ("" if item["tp_rank"] is None else "_rank" + str(item["tp_rank"]))
            with tempfile.TemporaryDirectory(prefix="qwen-routing-store-") as directory:
                env["QWEN_ROUTING_STORE"] = str(Path(directory) / "store")
                with (output / (tag + ".log")).open("w") as log:
                    result = subprocess.run(item["command"], cwd=output, env=env,
                                            stdout=log, stderr=subprocess.STDOUT)
            item["returncode"] = result.returncode
            if result.returncode:
                report["execution_completed"] = False
                break
        else:
            import torch
            report["execution_completed"] = True
            native = [torch.load(output / ("native_rank" + str(rank) + ".pt"), map_location="cpu")
                      for rank in range(tp)]
            comparisons = []
            for rank in range(tp):
                fake = torch.load(output / ("fake_rank" + str(rank) + ".pt"), map_location="cpu")
                observed = native[rank]
                row = {"tp_rank": rank, "weight_equal": torch.equal(observed["weight"], fake["weight"]),
                       "ep_results": []}
                for ep_rank in range(dimensions["ep"]):
                    expected, actual = observed["routes"][ep_rank], fake["routes"][ep_rank]
                    logits = observed["logits"][ep_rank]
                    rows = logits.shape[0]
                    local = slice(rows * rank, rows * (rank + 1))
                    expected_counts = torch.bincount(expected["indices"].flatten(), minlength=dimensions["experts"])
                    actual_counts = torch.bincount(actual["indices"].flatten(), minlength=dimensions["experts"])
                    experts_per_rank = dimensions["experts"] // dimensions["ep"]
                    row["ep_results"].append({
                        "ep_rank": ep_rank,
                        "hidden_states_equal": torch.equal(expected["hidden_states"], actual["hidden_states"]),
                        "local_logits_equal": torch.equal(logits, fake["logits"][ep_rank]),
                        "native_tp_logits_equal": all(torch.equal(logits, item["logits"][ep_rank]) for item in native),
                        "indices_shape_equal": list(expected["indices"].shape) == list(actual["indices"].shape),
                        "indices_equal": torch.equal(expected["indices"], actual["indices"]),
                        "local_indices_equal": torch.equal(expected["indices"][local], actual["indices"][local]),
                        "different_indices": int((expected["indices"] != actual["indices"]).sum()),
                        "scores_equal": torch.equal(expected["scores"], actual["scores"]),
                        "native_counts": expected_counts.tolist(), "fake_counts": actual_counts.tolist(),
                        "native_expert_rank_rows": expected_counts.reshape(dimensions["ep"], experts_per_rank).sum(1).tolist(),
                        "fake_expert_rank_rows": actual_counts.reshape(dimensions["ep"], experts_per_rank).sum(1).tolist(),
                    })
                comparisons.append(row)
            report["comparisons"] = comparisons
            report["routing_identity_pass"] = all(
                row["weight_equal"] and all(item["hidden_states_equal"] and item["local_logits_equal"]
                    and item["indices_equal"] and item["scores_equal"] for item in row["ep_results"])
                for row in comparisons)
        text = json.dumps(report, indent=2) + "\n"
        (output / "comparison.json").write_text(text)
        options.local_report.write_text(text)
        print("QWEN_FIXED_ROUTING", report.get("routing_identity_pass"), flush=True)
        return 0 if report["execution_completed"] else 1

    sys.path.insert(0, str(ROOT))
    import torch
    from types import SimpleNamespace
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.profiler.moe import sim_routing as module
    from megatron.training.global_vars import set_args

    fake = options.worker_mode == "fake"
    rank = options.tp_rank if fake else int(os.environ["RANK"])
    if rank is None or not 0 <= rank < tp:
        parser.error("fake mode needs a valid logical TP rank")
    set_args(SimpleNamespace(is_scaling_mode=fake, fake_tp=tp, tp_rank=rank, do_trace=False,
                             seed=options.seed, moe_routing_profile="default"))
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    world_size = int(os.environ["WORLD_SIZE"])
    store = torch.distributed.FileStore(os.environ["QWEN_ROUTING_STORE"], world_size)
    torch.distributed.init_process_group("nccl", store=store, rank=int(os.environ["RANK"]),
                                        world_size=world_size)
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=1 if fake else tp)
    model_parallel_cuda_manual_seed(options.seed)
    config = TransformerConfig(
        num_layers=value("--num-layers"), hidden_size=dimensions["hidden_size"],
        num_attention_heads=value("--num-attention-heads"), num_query_groups=value("--num-query-groups"),
        kv_channels=value("--kv-channels"), ffn_hidden_size=value("--ffn-hidden-size"),
        tensor_model_parallel_size=tp, expert_model_parallel_size=dimensions["ep"],
        sequence_parallel=True, params_dtype=torch.bfloat16, bf16=True,
        is_scaling_mode=fake, fake_tp=tp, num_moe_experts=dimensions["experts"],
        moe_router_topk=dimensions["topk"],
        moe_router_load_balancing_type=value("--moe-router-load-balancing-type", str),
        moe_token_dispatcher_type=value("--moe-token-dispatcher-type", str),
        moe_aux_loss_coeff=value("--moe-aux-loss-coeff", float))
    observations = {"logits": []}
    original = module.TopKRouterWrapper

    class ObservedRouter(original):
        def __init__(self, config):
            super().__init__(config)
            observations["weight"] = self.weight.detach().cpu().clone()

        def gating(self, inputs):
            logits = super().gating(inputs)
            observations["logits"].append(logits.detach().view(-1, dimensions["experts"]).cpu())
            return logits

    module.TopKRouterWrapper = ObservedRouter
    try:
        routes = module.sim_routing(config, (dimensions["sequence"] // tp,
                                            dimensions["micro_batch_size"], dimensions["hidden_size"]))
    finally:
        module.TopKRouterWrapper = original
    observations["routes"] = routes
    observations["python"] = sys.version
    observations["torch"] = torch.__version__
    observations["physical_world_size"] = torch.distributed.get_world_size()
    torch.save(observations, output / (options.worker_mode + "_rank" + str(rank) + ".pt"))
    torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
