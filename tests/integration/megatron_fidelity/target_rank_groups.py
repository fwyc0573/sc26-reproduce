"""Compare existing fake rank groups with the pinned target's actual generator."""

import argparse
import ast
import importlib.util
import json
from pathlib import Path
from typing import List


CASES = [
    ("gpt67b", 4, 1, 2, 1),
    ("qwen_replicas", 8, 1, 2, 2),
    ("qwen_tp", 8, 2, 2, 2),
    ("gpt175b_full_fake", 1024, 8, 8, 1),
    ("qwen_full_fake", 256, 8, 8, 4),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.target_source / "megatron/core/parallel_state.py"
    nodes = [
        node for node in ast.parse(source.read_text()).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and node.name in ("generate_masked_orthogonal_rank_groups", "RankGenerator", "_inject_gtp_remat_axis")
    ]
    namespace = {"List": List}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    baseline_source = Path(__file__).resolve().parents[3] / "megatron/profiler/sim_parallel_state.py"
    spec = importlib.util.spec_from_file_location("baseline_sim_groups", baseline_source)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    order = "tp-cp-ep-dp-pp"
    results = []
    for name, world, tp, pp, ep in CASES:
        dp = world // tp // pp
        old = baseline.sim_initialize_model_parallel(
            world_size=world, tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp, context_parallel_size=1,
            expert_model_parallel_size=ep,
        )
        dense = namespace["RankGenerator"](
            tp=tp, ep=1, dp=dp, pp=pp, cp=1,
            order=namespace["_inject_gtp_remat_axis"](order, after="cp"),
        )
        expert = namespace["RankGenerator"](
            tp=tp, ep=ep, dp=dp // ep, pp=pp, cp=1,
            order=namespace["_inject_gtp_remat_axis"](order, after="ep"),
        )
        checks = {}
        for old_key, generator, token in [
            ("tensor_model_parallel_global_ranks", dense, "tp"),
            ("pipeline_global_ranks", dense, "pp"),
            ("data_parallel_global_ranks", dense, "dp"),
            ("expert_model_parallel_group", expert, "ep"),
            ("data_modulo_expert_parallel_group", expert, "dp"),
            ("tensor_and_expert_parallel_group", expert, "tp-ep"),
        ]:
            actual = generator.get_ranks(token)
            checks[old_key] = {
                "match": old[old_key] == actual,
                "target_group_size": len(actual[0]), "target_group_count": len(actual),
            }
        results.append({
            "case": name, "world": world, "tp": tp, "pp": pp, "dp": dp,
            "ep": ep, "etp": tp, "cp": 1, "gtp_remat": 1, "checks": checks,
        })
    args.output.write_text(json.dumps({
        "method": "Execute unmodified target RankGenerator AST and old sim initializer; group structure only, no CUDA or distributed execution.",
        "cases": results,
    }, indent=2) + "\n")
    for result in results:
        passed = all(check["match"] for check in result["checks"].values())
        print(result["case"], "PASS" if passed else "FAIL")
    assert all(check["match"] for result in results for check in result["checks"].values())


if __name__ == "__main__":
    main()
