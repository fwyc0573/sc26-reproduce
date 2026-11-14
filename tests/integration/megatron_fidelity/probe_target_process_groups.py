"""Qualify native target process-group bootstrap and CPU shard construction."""

import argparse
from contextlib import redirect_stdout
import io
import os
from dataclasses import fields
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from target_rank_groups import CASES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--temporary-directory", type=Path, required=True)
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--ffn-hidden-size", type=int, required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=[case[0] for case in CASES])
    options = parser.parse_args()
    target = options.target_source.resolve()
    sys.path.insert(0, str(target))
    import pretrain_gpt as entry
    import torch
    import torch.distributed as distributed
    from megatron.core import parallel_state
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
    from megatron.core.model_parallel_config import ModelParallelConfig
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding
    from megatron.training.global_vars import unset_global_variables

    source = Path(__file__).resolve().parents[3] / "megatron/profiler/core020_process_groups.py"
    spec = importlib.util.spec_from_file_location("target_logical_groups", source)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    if not Path(parallel_state.__file__).resolve().is_relative_to(target):
        raise ValueError("Native bootstrap must come from the supplied target source")

    def initialize(weight):
        with torch.no_grad():
            weight.copy_(torch.arange(weight.numel(), dtype=weight.dtype).reshape(weight.shape))

    hidden, ffn, vocab = options.hidden_size, options.ffn_hidden_size, options.vocab_size
    report = {"python": sys.version, "torch": torch.__version__, "target_source": str(target),
              "adapter": str(source), "execution_completed": False, "cases": [],
              "probe_dimensions": {"hidden": hidden, "ffn": ffn, "vocab": vocab},
              "scope": "Native bootstrap, explicit collection, metadata, CPU initialization and "
                       "shard-layout qualification. Communication, GPU execution and timing are unqualified."}
    options.temporary_directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="target-groups-", dir=options.temporary_directory) as scratch:
        distributed.init_process_group("gloo", init_method=Path(scratch, "rendezvous").as_uri(),
                                       rank=0, world_size=1)
        try:
            for name, world, tp, pp, ep in CASES:
                if options.cases is not None and name not in options.cases:
                    continue
                ranks = (range(world) if world <= 8 else sorted({0, tp - 1, world // 2, world - tp, world - 1}))
                arguments = [str(target / "pretrain_gpt.py"), "--num-layers", str(pp),
                    "--hidden-size", str(hidden), "--ffn-hidden-size", str(ffn),
                    "--num-attention-heads", str(max(tp, 1)), "--seq-length", "16",
                    "--max-position-embeddings", "16", "--micro-batch-size", "1",
                    "--global-batch-size", str(world // tp // pp),
                    "--tensor-model-parallel-size", str(tp), "--pipeline-model-parallel-size", str(pp),
                    "--expert-model-parallel-size", str(ep), "--expert-tensor-parallel-size", str(tp),
                    "--vocab-size", str(vocab), "--tokenizer-type", "NullTokenizer", "--mock-data"]
                if ep > 1:
                    arguments.extend(["--num-experts", str(ep), "--untie-embeddings-and-output-weights",
                                      "--disable-bias-linear"])
                    if tp > 1:
                        arguments.append("--sequence-parallel")
                with patch.object(sys, "argv", arguments), patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": str(world)}), redirect_stdout(io.StringIO()):
                    native_args = entry.parse_and_validate_args()
                case = {"name": name, "world": world, "tp": tp, "pp": pp, "ep": ep,
                        "native_arguments": arguments, "untied_embeddings": ep > 1, "ranks": []}
                for rank in ranks:
                    config = ModelParallelConfig(tensor_model_parallel_size=tp,
                        pipeline_model_parallel_size=pp, expert_model_parallel_size=ep,
                        expert_tensor_parallel_size=tp, use_cpu_initialization=True,
                        perform_initialization=True, params_dtype=torch.float32, pipeline_dtype=torch.float32,
                        gradient_accumulation_fusion=False, sequence_parallel=tp > 1 and ep > 1)
                    with adapter.logical_model_parallel(
                            rank, world, tp, pp, ep, get_embedding_ranks=entry.get_embedding_ranks) as collection:
                        assert isinstance(collection, ProcessGroupCollection)
                        assert distributed.get_rank() == rank and distributed.get_world_size() == world
                        groups = {}
                        for field in fields(collection):
                            group = getattr(collection, field.name)
                            if group is None:
                                continue
                            assert isinstance(group, distributed.ProcessGroup)
                            members = distributed.get_process_group_ranks(group)
                            assert group.size() == len(members) and members[group.rank()] == rank
                            assert distributed.get_global_rank(group, group.rank()) == rank
                            assert distributed.get_group_rank(group, rank) == group.rank()
                            groups[field.name] = {"members": members, "local_rank": group.rank(),
                                                  "size": group.size(), "description": group.description}
                        assert collection.tp.size() == tp and collection.pp.size() == pp
                        assert collection.dp.size() == world // tp // pp
                        assert collection.ep.size() == ep and collection.expt_tp.size() == tp
                        assert collection.expt_dp.size() == world // tp // pp // ep
                        assert parallel_state.get_pipeline_model_parallel_rank() == collection.pp.rank()
                        pp_members = list(collection.pp.members)
                        expected_embedding_members = ([pp_members[0]] if ep > 1 else sorted({pp_members[0], pp_members[-1]}))
                        if rank in expected_embedding_members:
                            assert list(collection.embd.members) == expected_embedding_members
                        else:
                            assert collection.embd is None
                        ddp = DistributedDataParallelConfig(use_distributed_optimizer=False,
                                                           num_distributed_optimizer_instances=1)
                        model = SimpleNamespace(ddp_config=ddp)
                        optimizer_groups = collection.setup_process_groups_for_optimizer(
                            collection, [model], use_gloo_process_groups=False)
                        assert optimizer_groups["mp_group"] is collection.mp
                        assert optimizer_groups["expt_tp_pp_group"] is collection.tp_ep_pp
                        assert optimizer_groups["dp_group"] is collection.dp
                        ddp_groups = collection.setup_process_groups_for_ddp(collection, config, ddp)
                        assert ddp_groups["dp_group"] is collection.dp
                        embedding = VocabParallelEmbedding(vocab, hidden, config=config,
                            init_method=initialize, tp_group=collection.tp, pg_collection=collection)
                        column = ColumnParallelLinear(hidden, ffn, config=config, init_method=initialize,
                            bias=False, tp_group=collection.tp, pg_collection=collection)
                        row = RowParallelLinear(ffn, hidden, config=config, init_method=initialize,
                            bias=False, input_is_parallel=True, skip_bias_add=True,
                            tp_group=collection.tp, pg_collection=collection)
                        local = collection.tp.rank()
                        expected_embedding = torch.arange(vocab * hidden, dtype=torch.float32).reshape(vocab, hidden).chunk(tp, 0)[local]
                        expected_column = torch.arange(ffn * hidden, dtype=torch.float32).reshape(ffn, hidden).chunk(tp, 0)[local]
                        expected_row = torch.arange(hidden * ffn, dtype=torch.float32).reshape(hidden, ffn).chunk(tp, 1)[local]
                        exact = all(torch.equal(module.weight, expected) for module, expected in
                                    ((embedding, expected_embedding), (column, expected_column), (row, expected_row)))
                        assert exact
                        case["ranks"].append({"rank": rank, "groups": groups, "cpu_initialization_exact": exact,
                            "embedding_weight_shape": list(embedding.weight.shape),
                            "column_weight_shape": list(column.weight.shape), "row_weight_shape": list(row.weight.shape)})
                    assert not parallel_state.model_parallel_is_initialized()
                    assert distributed.get_rank() == 0 and distributed.get_world_size() == 1
                unset_global_variables()
                report["cases"].append(case)
                print("TARGET_PROCESS_GROUPS_CASE_PASS", name, len(case["ranks"]), flush=True)
        finally:
            distributed.destroy_process_group()
    identities = [source, Path(__file__), target / "megatron/core/parallel_state.py",
                  target / "megatron/core/process_groups_config.py", target / "megatron/core/tensor_parallel/layers.py", target / "pretrain_gpt.py",
                  target / "megatron/training/arguments.py"]
    report.update(execution_completed=True, passed=True,
                  source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in identities})
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print("TARGET_PROCESS_GROUPS_PASS", sum(len(case["ranks"]) for case in report["cases"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
