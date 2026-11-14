"""Check complete-step Qwen command construction and native qualification refusals."""

import hashlib
import json
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "integration/megatron_fidelity"
sys.path.insert(0, str(SCRIPTS))
import run_qwen_expert_receive_probe as probe
from qualify_qwen_optimizer_inputs import load_qualified_inputs


def write_json(path, value):
    path.write_text(json.dumps(value))
    return path


def prepared_case(tmp_path, tp):
    case = "tensor_parallel" if tp == 2 else "expert_replicas"
    dp = 8 // (tp * 2)
    directory = Path("/mnt/codesign-exp/ycfeng/qwen_complete_replay_fixture")
    audit_directory = directory / "native" / case
    environment = {"GPUS_PER_NODE": "8", "TP": str(tp), "PP": "2", "EP": "2", "CP": "1",
        "MODEL_PROFILE": "smoke", "NUM_MICBATCH": "8", "MICRO_BATCH_SIZE": "1", "SEQ_LEN": "256",
        "GLOBAL_BATCH_SIZE": str(dp * 8), "TRAIN_ITERS": "2", "DO_TRACE": "False",
        "OVERLAP_GRAD_REDUCE": "0", "MODE": "distributed"}
    commands = write_json(tmp_path / "commands.json", {"cases": [{"case": case, "environment": environment,
        "world_size": 8, "data_parallel_size": dp, "microbatches": 8}]})
    work = write_json(tmp_path / "work.json", {"execution_completed": True, "warmup_steps": 1,
        "measured_steps": 1, "deterministic_backward": True, "commands": [{"case": case, "world_size": 8,
        "command": ["--train-iters", "2", "--lr-decay-iters", "2"],
        "ranks": [{"rank": rank, "raw_audit": str(audit_directory / f"rank{rank}.json")} for rank in range(8)]}]})
    work_hash = hashlib.sha256(work.read_bytes()).hexdigest()
    pipeline = write_json(tmp_path / "pipeline.json", {"execution_completed": True,
        "native_work_sha256": work_hash, "case_ranks": [{"case": case, "rank": rank,
            "directory": str(directory / "pipeline" / case / f"rank{rank}"), "tensors": [
                {"filename": f"{'grad' if rank < 4 else 'activation'}_to_rank{rank}_iter{step}_mb{mb}.pt"}
                for step in range(2) for mb in range(8)]} for rank in range(8)]})
    argv = ["probe.py", "--native-command-report", str(commands), "--native-work-report", str(work),
        "--native-pipeline-ready", str(pipeline), "--native-expert-audit-directory", str(audit_directory),
        "--cloud-directory", str(directory / "fake"), "--local-report", str(tmp_path / "result.json"), "--dry-run"]
    if tp == 2:
        parallel = write_json(tmp_path / "parallel.json", {"passed": True, "execution_completed": True,
            "steps": 2, "ranks": list(range(8)), "native_work_sha256": work_hash})
        optimizer = write_json(tmp_path / "optimizer.json", {"passed": True, "execution_completed": True,
            "steps": 2, "inspection": {"payloads": []}, "native_work_report": str(work), "native_work_sha256": work_hash,
            "native_input_directory": str(directory / "reductions" / case),
            "source_sha256": {name: hashlib.sha256((SCRIPTS / name).read_bytes()).hexdigest() for name in (
                "qualify_qwen_optimizer_inputs.py", "inspect_qwen_reduction_inputs.py", "dense_reduction_replay.py")}})
        argv.extend(["--native-parallel-ready", str(parallel), "--native-optimizer-ready", str(optimizer),
                     "--native-reduction-input-directory", str(directory / "reductions" / case)])
    else:
        expert = [write_json(tmp_path / f"expert{step}.json", {"passed": True, "step": step,
                  "boundaries": [{"rank": rank} for rank in range(8)]}) for step in range(2)]
        argv.extend(["--native-expert-ready", *map(str, expert)])
    return argv


@pytest.mark.parametrize("tp", [1, 2])
def test_existing_runner_constructs_all_ranks_with_matching_work_and_scheduler(tmp_path, monkeypatch, capsys, tp):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", prepared_case(tmp_path, tp))
    assert probe.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["commands"]) == 8
    assert report["steps"] == 2
    assert report["deterministic_backward"]
    for rank, row in enumerate(report["commands"]):
        command = row["command"]
        assert row["rank"] == rank and row["expected_microbatches"] == 8
        assert str(SCRIPTS / "replay_qwen_expert_receives.py") in command
        assert "--native-replay-directory" in command and "--deterministic-backward" in command
        for flag, expected in (("--fake-tp", str(tp)), ("--fake-pp", "2"), ("--fake-exp", "2"),
            ("--fake-current-rank-id", str(rank)), ("--train-iters", "2"), ("--lr-decay-iters", "2"),
            ("--trace-start", "1"), ("--scaling-min-warmup-iters", "0"), ("--scaling-profile-iters", "2")):
            assert command[command.index(flag) + 1] == expected
        assert ("--native-parallel-ready" in command) == (tp == 2)
        assert ("--native-expert-ready" in command) == (tp == 1)


@pytest.mark.parametrize("change", ["step", "rank", "work", "unqualified", "optimizer_source"])
def test_tp2_command_refuses_unmatched_native_readiness(tmp_path, monkeypatch, change):
    argv = prepared_case(tmp_path, 2)
    path = tmp_path / ("optimizer.json" if change == "optimizer_source" else "parallel.json")
    ready = json.loads(path.read_text())
    if change == "step":
        ready["steps"] = 1
    elif change == "rank":
        ready["ranks"].pop()
    elif change == "work":
        ready["native_work_sha256"] = "another-work-report"
    elif change == "unqualified":
        ready["passed"] = False
    else:
        ready["source_sha256"]["dense_reduction_replay.py"] = "changed-source"
    write_json(path, ready)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError):
        probe.main()


def test_optimizer_readiness_rejects_changed_operand_without_loading_tensors(tmp_path):
    prepared_case(tmp_path, 2)
    operand = tmp_path / "collective0.pt"
    operand.write_bytes(b"not-a-tensor")
    manifest = write_json(tmp_path / "collectives.json", {})
    ready_path = tmp_path / "optimizer.json"
    ready = json.loads(ready_path.read_text())
    ready["inspection"] = {"payloads": [{"path": str(operand), "bytes": operand.stat().st_size,
        "mtime_ns": operand.stat().st_mtime_ns, "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}]}
    write_json(ready_path, ready)
    assert load_qualified_inputs(ready_path)["passed"]
    operand.write_bytes(b"changed")
    with pytest.raises(ValueError, match="operand changed"):
        load_qualified_inputs(ready_path)


@pytest.mark.parametrize("incomplete", [False, True])
def test_training_entry_keeps_replay_active_from_model_setup_through_each_optimizer(tmp_path, monkeypatch, incomplete):
    from contextlib import contextmanager, nullcontext
    from types import ModuleType, SimpleNamespace
    import torch
    import replay_qwen_expert_receives as entry

    argv = prepared_case(tmp_path, 2)
    audit = tmp_path / "audits"
    audit.mkdir()
    for rank in range(8):
        write_json(audit / f"rank{rank}.json", {"source": str(tmp_path), "arguments": {"world_size": "8", "tensor_model_parallel_size": 2,
            "expert_model_parallel_size": 2, "data_parallel_size": 2,
            "pipeline_model_parallel_size": 2, "context_parallel_size": 1}})
    parallel_path = tmp_path / "parallel.json"
    ready = json.loads(parallel_path.read_text())
    ready["native_directory"] = str(tmp_path / "parallel")
    write_json(parallel_path, ready)
    destination = tmp_path / "outputs"
    args = SimpleNamespace(is_scaling_mode=True, fake_tp=2, fake_exp=2, overlap_grad_reduce=False,
        fake_current_rank_id=0, fake_local_rank=0, fake_world_size=8, fake_pp=2, current_iter=0)
    logical = SimpleNamespace(dp_groups=[0, 2], dp_modulo_exp_groups=[0], mp_groups=[0, 1, 4, 5],
                              tp_groups=[0, 1], exp_groups=[0, 2])
    modules = {}

    def module(name):
        if name in modules:
            return modules[name]
        value = ModuleType(name)
        modules[name] = value
        monkeypatch.setitem(sys.modules, name, value)
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(module(parent), child, value)
        return value

    training = module("megatron.training.training")
    module("megatron.training").get_args = lambda: args
    module("megatron.training.utils").unwrap_model = lambda model: model
    fake = module("megatron.profiler.utils")
    fake.sim_forward_step = lambda: None
    module("megatron.profiler.cmd").CMD = SimpleNamespace(replay_io_range=lambda args: nullcontext())
    module("megatron.core.tensor_parallel.mappings")._profiled_all_to_all_single = lambda *args: None
    module("megatron.core.transformer.moe.moe_layer").MoELayer = type("MoELayer", (), {})
    class Bucket:
        def __init__(self):
            self.grad_data = torch.ones(2)
        def start_grad_sync(self):
            self.grad_data.mul_(0.5)
    module("megatron.core.distributed.param_and_grad_buffer").Bucket = Bucket
    module("megatron.profiler.parallel_group_manager").ParallelGroupManager = lambda **kwargs: SimpleNamespace(
        get_all_groups=lambda: None)
    module("megatron.profiler.rank_manager").RankManager = lambda *args: SimpleNamespace(get_rank_zoos=lambda: {0: logical})
    native_state = audit / "megatron/core/parallel_state.py"
    native_state.parent.mkdir(parents=True)
    native_state.write_bytes((Path(__file__).resolve().parents[3] / "megatron/core/parallel_state.py").read_bytes())
    for rank in range(8):
        path = audit / f"rank{rank}.json"
        row = json.loads(path.read_text())
        row["source"] = str(audit)
        write_json(path, row)
    class EvidencePath(type(Path())):
        def relative_to(self, other, *args):
            if str(other) == "/mnt/codesign-exp/ycfeng":
                return Path("fixture")
            return super().relative_to(other, *args)
    monkeypatch.setattr(entry, "Path", EvidencePath)
    reductions, parallels, contexts = [], [], []
    class Reduction:
        def __init__(self, directory, rank, step, **kwargs):
            self.calls = []
            reductions.append(self)
        def all_reduce(self, tensor, op, members):
            self.calls.append({"members": members, "local_input_exact": True, "output_exact": True})
        def finish(self):
            return self.calls
    class Parallel:
        def __init__(self, directory, rank, step, readiness):
            self.step = step
            parallels.append(self)
        def finish(self):
            if incomplete:
                raise ValueError("Fake did not consume every qualified native parallel boundary")
            return [{"local_input_exact": True, "input_only_output_exact": True}]
    monkeypatch.setattr(entry, "DenseReductionReplay", Reduction)
    monkeypatch.setattr(entry, "ParallelCollectiveReplay", Parallel)
    active = None
    replay_groups = None
    @contextmanager
    def mappings(active_replay, groups, replay_range):
        nonlocal active, replay_groups
        active = active_replay
        replay_groups = groups
        contexts.append("enter")
        try:
            yield
        finally:
            contexts.append("exit")
    monkeypatch.setattr(entry, "replay_parallel_mappings", mappings)
    model_group = object()
    dense, expert = Bucket(), Bucket()
    model = SimpleNamespace(buffers=[SimpleNamespace(buckets=[dense])],
        expert_parallel_buffers=[SimpleNamespace(buckets=[expert])], named_modules=lambda: [])
    def step():
        torch.distributed.all_reduce(torch.ones(1), group=model_group)
    optimizer = SimpleNamespace(get_model_parallel_group=lambda: model_group, step=step)
    def setup():
        assert contexts == ["enter"] and active() is None
        return [model], optimizer, None
    training.setup_model_and_optimizer = setup
    def capture():
        training.setup_model_and_optimizer()
        assert replay_groups() == {"tp": logical.tp_groups, "exp": logical.exp_groups}
        for ordinal in range(2):
            args.current_iter = ordinal
            fake.sim_forward_step()
            fake.sim_forward_step()
            assert active().step == ordinal
            dense.start_grad_sync()
            expert.start_grad_sync()
            optimizer.step()
    module("audit_old_dense_work").main = capture
    modules["audit_old_dense_work"].__file__ = str(SCRIPTS / "audit_old_dense_work.py")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["entry.py", "--native-expert-audit-directory", str(audit),
        "--native-parallel-ready", str(parallel_path), "--native-optimizer-ready", str(tmp_path / "optimizer.json"),
        "--native-reduction-input-directory", argv[argv.index("--native-reduction-input-directory") + 1],
        "--output-directory", str(destination)])
    if incomplete:
        with pytest.raises(ValueError, match="did not consume every"):
            entry.main()
    else:
        entry.main()
    report = json.loads((destination / "expert_receive_replay.json").read_text())
    assert report["completed"] == (not incomplete)
    assert report["members"] == logical.exp_groups
    assert contexts == ["enter", "exit"]
    assert len(parallels) == len(reductions) == (1 if incomplete else 2)
    for reduction in reductions:
        assert [row["members"] for row in reduction.calls] == [[0, 2], [0], [0, 1, 4, 5]]
