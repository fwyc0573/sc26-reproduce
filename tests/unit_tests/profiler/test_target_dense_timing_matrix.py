"""CPU regressions for formal Dense matrix isolation, accounting and strict workers."""

from collections import Counter
import copy
from dataclasses import replace
from functools import lru_cache
import importlib
from itertools import product
import json
import math
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parent))  # local unit fixture helpers
ROOT = Path(__file__).resolve().parents[3]
INTEGRATION = ROOT / "tests/integration/megatron_fidelity"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    timing = importlib.import_module("target_dense_timing_matrix")
    registered_evidence = timing.operand_evidence

    def evidence(case="dense", task=None):
        files = registered_evidence(case, task)
        if timing.get_case(case).name == "dense" and task is None:
            # Retained native argv is a test fixture, not fresh input qualification.
            files["native_business"] = timing.ORIGINAL / "target_dense_operand_business_1115fk.json"
        return files

    monkeypatch.setattr(timing, "operand_evidence", evidence)
    return SimpleNamespace(
        timing=timing,
        cases=importlib.import_module("target_timing_cases"),
        fake=importlib.import_module("target_dense_fake_work"),
        launcher=importlib.import_module("submit_target_dense_timing_matrix"),
        worker=importlib.import_module("run_target_dense_timing_matrix"),
        release=importlib.import_module("release_target_dense_timing_matrix"))


@lru_cache(maxsize=1)
def cmd_formatter():
    from capture_target_native import load_module
    return load_module('fixture_cmd', ROOT / 'megatron/profiler/cmd.py').CMD._format_trace_line


def pp_trace(case, rank, name, batch):
    stage = rank // (case.world // case.pp)
    long = 's4096' in case.name
    qwen = case.family == 'qwen'
    shape = [(4096 if long else 256) // case.cp // (case.tp if qwen else 1), 1, 1024 if qwen else 4096]
    dtype = 'torch.bfloat16' if qwen or case.dense_te else 'torch.float16'
    op = ('send_forward', 'recv_backward', 'send_backward', 'recv_forward').index(name)
    uid = f'cmd-{rank:02x}{op:02x}{batch:08x}'
    return cmd_formatter()(rank, name, dict(stage_id=stage, batch_id=batch, mg_state='steady', duration=0.,
        description=None, group_kind='pp', cmd_uid=uid, op_semantics=None,
        finalize_base_duration_ms=None, input__shape=shape, input__dtype=dtype, timestamp=123.))


def producer_capture(case, mode, warmups):
    """Rank zero's CMD producer on a CPU clock, with the native PP message wrapper."""
    import ast
    from contextlib import contextmanager
    from functools import wraps
    from itertools import count
    import math
    import time
    from unittest.mock import patch
    import torch
    from capture_target_native import load_module
    from target_dense_timing_matrix import expected_counts, pipeline_tensor

    cmd = load_module('cpu_trace_cmd', ROOT / 'megatron/profiler/cmd.py')
    source = ROOT / 'megatron/profiler/core020_capture.py'
    capture_class = next(node for node in ast.parse(source.read_text()).body
                         if isinstance(node, ast.ClassDef) and node.name == 'CoarseCapture')
    namespace = dict(contextmanager=contextmanager, wraps=wraps, math=math, time=time,
                     SimpleNamespace=SimpleNamespace)
    # Execute the production class without importing the native training runtime.
    exec(compile(ast.Module(body=[capture_class], type_ignores=[]), str(source), 'exec'), namespace)

    class CpuCmd(cmd.CMD):
        def __init__(self, **kw):
            super().__init__(use_cuda=False, **kw)

    cap = namespace['CoarseCapture'](CpuCmd, warmups, mode)
    cap.rank = cap.stage = 0
    cap.state = 'steady'
    cap.microbatches, cap.warmup_microbatches = case.microbatches, min(case.microbatches, case.pp - 1)
    cap.parent_timing_basis = 'inclusive_of_exchanges_and_waits'
    shape, dtype = pipeline_tensor(case)
    tensor = SimpleNamespace(shape=shape, dtype=dtype)
    comm = SimpleNamespace(config=SimpleNamespace(pipeline_dtype=dtype))
    pipeline = cap.pipeline(lambda comm, **kw: None)
    coarse = expected_counts(0, 'on', case)['coarse_per_measured_step']
    samples = []
    ticks = count(1)
    with patch.object(cmd, 'time', SimpleNamespace(perf_counter=lambda: next(ticks) / 1000)), patch.object(torch.cuda, 'synchronize'):
        for i in range(case.steps):
            cap.current = dict(ordinal=i, measured=i >= warmups, commands=[], forward_count=case.microbatches,
                               backward_count=case.microbatches, optimizer_count=1)
            for name, width in coarse.items():
                for _ in range(width):
                    with cap.operation(name):
                        pass
            for _ in range(case.microbatches):
                pipeline(comm, tensor_send_next=tensor, tensor_send_prev=None, recv_next=True, recv_prev=False, tensor_shape=shape)
            samples.append(cap.current)
    return samples, cap.traces.get(0, [])


def colliding_pp_traces(lines):
    from target_dense_timing_matrix import trace_parser
    parse = trace_parser()
    first = next(i for i, line in enumerate(lines) if ':send_forward(' in line)
    uid = parse(lines[first])[2]['cmd_uid']
    for name in ('recv_backward', 'forward_step'):
        donor = next(line for line in lines if f':{name}(' in line)
        duplicate = parse(donor)[2]['cmd_uid']
        assert uid != duplicate
        yield [*lines[:first], lines[first].replace(uid, duplicate), *lines[first+1:]]


def fixture_line(row, name, batch):
    from target_timing_cases import get_case
    if name in row['expected']['pp_per_measured_step']:
        return pp_trace(get_case(row.get('case', 'dense')), row['rank'], name, batch)
    op = list(row['expected']['coarse_per_measured_step']).index(name) if name != 'ddp_grad_comm' else 15
    return f"rank:{row['rank']}:{name}(batch_id={batch},duration=1.0,cmd_uid=cmd-f{op:x}{batch:010x})"


def coarse_commands(row, step):
    return [dict(name=name, duration_ms=1., trace=fixture_line(row, name, step * width + i))
            for name, width in row['expected']['coarse_per_measured_step'].items() for i in range(width)]


def capture(row):
    expected = row["expected"]
    samples = [{"ordinal": ordinal, "iteration": ordinal + 1, "measured": ordinal >= 5,
                "forward_count": 4, "backward_count": 4, "optimizer_count": 1,
                "commands": coarse_commands(row, ordinal - 5) if ordinal >= 5 else []}
               for ordinal in range(15)]
    verdict = {"rank": row["rank"], "timing_mode": row["mode"], "warmup_steps": 5,
               "recorded_steps": 15, "pipeline_receives": 60, "execution_completed": True,
               "passed": True, "samples": samples,
               "reductions": [{"ordinal": ordinal, "collectives": [{"local_input_exact": True, "output_exact": True}]}
                              for ordinal in range(15)]}
    lines = [fixture_line(row, name, step * count + i) for step in range(10)
             for name, count in {**expected["coarse_per_measured_step"], **expected["pp_per_measured_step"]}.items()
             for i in range(count)]
    return verdict, lines


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("mode", ("off", "on", "nvtx", "on_nvtx"))
def test_mode_specific_counts(modules, rank, mode):
    expected = modules.timing.expected_counts(rank, mode)
    timed = mode in ("on", "on_nvtx")
    assert expected["coarse_records"] == ((160 if rank < 2 else 200) if timed else 0)
    assert expected["pp_records"] == (80 if timed else 0)
    assert expected["raw_records"] == ((240 if rank < 2 else 280) if timed else 0)
    assert expected["pipeline_receives"] == 60 and expected["strict_reductions"] == 15
    assert expected["profile_required"] == (mode in ("nvtx", "on_nvtx"))
    row = next(row for row in modules.timing.rank_commands("/example", rank) if row["mode"] == mode)
    verdict, lines = capture(row)
    observed = modules.timing.validate_capture(verdict, row, lines)
    assert observed["coarse_records"] == expected["coarse_records"]
    assert observed["pp_records"] == expected["pp_records"]


@pytest.mark.parametrize("case_name", ["dense", "expert_replicas", "tensor_parallel",
                                      "dense_overlap", "expert_replicas_overlap"])
@pytest.mark.parametrize("mode", ("off", "on", "nvtx", "on_nvtx"))
def test_single_chunk_optimizer_record_counts(modules, case_name, mode):
    case = modules.cases.get_case(case_name)
    business = (qwen_overlap_business(case) if case.family == "qwen" else overlap_business(case))
    for rank in range(case.world):
        expected = modules.timing.expected_counts(rank, mode, case, business)
        coarse = expected["coarse_per_measured_step"]
        assert coarse.get("optimizer_step", 0) == (3 if mode in ("on", "on_nvtx") else 0)
        assert expected["coarse_records"] == 10 * sum(coarse.values())
        assert expected["raw_records"] == expected["coarse_records"] + expected["pp_records"]


@pytest.mark.parametrize("mode", ("on", "on_nvtx"))
def test_optimizer_reset_serialization_preserves_update_count_and_refusals(modules, mode):
    timing = modules.timing
    case = modules.cases.get_case("dense")
    expected = timing.expected_counts(0, mode, case)
    samples, lines = producer_capture(case, mode, 5)
    for sample in samples:
        assert sample["optimizer_count"] == 1
        commands = [command for command in sample["commands"] if command["name"] == "optimizer_step"]
        assert len(commands) == (3 if sample["measured"] else 0)
    parsed = [timing.trace_parser()(line)[2] for line in lines if ":optimizer_step(" in line]
    assert len(parsed) == 30
    assert [fields["batch_id"] for fields in parsed] == list(range(30))
    assert len({fields["cmd_uid"] for fields in parsed}) == 30

    def validate(records, trace):
        return timing.validate_sample_records(case, 0, mode, expected, records, trace, 5)

    assert validate(samples, lines)["optimizer_step"] == 30
    first_reset = next(command for command in samples[5]["commands"] if command["name"] == "optimizer_step")
    missing_trace = lines.copy()
    missing_trace.remove(first_reset["trace"])
    with pytest.raises(ValueError, match="Raw coarse/PP trace counts changed"):
        validate(samples, missing_trace)
    missing_business = copy.deepcopy(samples)
    missing_business[5]["commands"].remove(first_reset)
    with pytest.raises(ValueError, match="Per-step coarse command counts changed"):
        validate(missing_business, lines)
    extra_update = copy.deepcopy(samples)
    extra_update[5]["optimizer_count"] = 3
    with pytest.raises(ValueError, match="Fake work counts changed"):
        validate(extra_update, lines)


def test_order_and_separate_outputs(modules):
    rows = [row for rank in range(4) for row in modules.timing.rank_commands("/matrix", rank)]
    assert len(rows) == 48
    for field in ("directory", "output_directory", "log", "rank_business", "trace"):
        assert len({row[field] for row in rows}) == 48
    assert len({row["profile"] for row in rows if row["profile"]}) == 24
    for rank in range(4):
        selected = [row for row in rows if row["rank"] == rank]
        assert [(row["repetition"], row["mode"]) for row in selected] == [
            (repetition, mode) for repetition in range(3) for mode in modules.timing.MODES]
        for row in selected:
            command = row["command"]
            assert command[command.index("--output-directory") + 1] == row["output_directory"]
            assert command[command.index("--rank") + 1] == str(rank)
            assert command[command.index("--warmup-steps") + 1] == "5"
            assert (command[0] == "nsys") == row["expected"]["profile_required"]
    assert sum(row["expected"]["coarse_records"] for row in rows) == 4320
    assert sum(row["expected"]["pp_records"] for row in rows) == 1920


def overlap_business(case):
    ranks = []
    for rank in range(case.world):
        group_ranks = [rank % 2, rank % 2 + 2]
        ranks.append({"rank": rank, "report": f"/native/rank{rank}.json",
            "report_sha256": "a" * 64, "bucket_layout": [{
                "buffer_kind": "dense", "buffer_index": 0, "chunk_index": 0,
                "param_dtype": "torch.float32", "grad_dtype": "torch.float32",
                "bucket_id": 0, "bucket_offset": 0, "bucket_numel": 4,
                "bucket_numel_unpadded": 4, "param_count": 1,
                "parameters": [f"rank{rank}.weight"], "group_ranks": group_ranks}]})
    return {"case": case.name, "execution_completed": True,
        "qualified_native_operands": True, "ranks": ranks}


def qwen_overlap_business(case):
    ranks = []
    for rank in range(case.world):
        stage = rank // 4
        dense = list(range(stage * 4, stage * 4 + 4))
        layout = []
        for kind, members, count in (("dense", dense, 2 if stage == 0 else 1),
                                      ("expert", dense[rank % 2::2], 1)):
            for bucket in range(count):
                layout.append({"buffer_kind": kind, "buffer_index": 0, "chunk_index": 0,
                    "param_dtype": "torch.bfloat16", "grad_dtype": "torch.float32",
                    "bucket_id": bucket, "bucket_offset": bucket * 4, "bucket_numel": 4,
                    "bucket_numel_unpadded": 4, "param_count": 1,
                    "parameters": [f"stage{stage}.{kind}.weight{bucket}"], "group_ranks": members})
        ranks.append({"rank": rank, "report": f"/native/rank{rank}.json",
            "report_sha256": "a" * 64, "bucket_layout": layout})
    return {"case": case.name, "execution_completed": True,
        "qualified_native_operands": True, "ranks": ranks}


def test_qwen_overlap_matrix_routes_all_rows_to_qwen_fake_worker_and_binds_layout(modules):
    case = modules.cases.get_case("expert_replicas_overlap")
    business = qwen_overlap_business(case)
    rows = [row for rank in range(case.world)
            for row in modules.timing.rank_commands("/qwen-matrix", rank, case, business)]

    assert len(rows) == 8 * 3 * 4
    assert {(row["rank"], row["repetition"], row["mode"]) for row in rows} == {
        (rank, repetition, mode)
        for rank in range(8) for repetition in range(3)
        for mode in modules.timing.MODES}
    for row in rows:
        command = row["command"]
        assert any(Path(argument).name == "target_qwen_fake_work.py" for argument in command)
        assert command[command.index("--case") + 1] == case.name
        assert row["expected"]["ddp_bucket_layout"] == business["ranks"][row["rank"]]["bucket_layout"]
        assert row["expected"]["ddp_grad_comm_per_measured_step"] == (
            len(business["ranks"][row["rank"]]["bucket_layout"]) if row["mode"] in ("on", "on_nvtx") else 0)


def test_registered_overlap_minutes_match_published_receipts_exactly(modules, monkeypatch):
    timing = modules.timing
    case = modules.cases.get_case("expert_replicas_overlap")
    version = modules.cases.allocation_policy(case)
    _, bounds = timing.registered_policy(version)
    records = copy.deepcopy(modules.cases.resolve_allocation_bounds(bounds[case.name]))
    units = timing.unit_contract(case, version)
    assert len(units) == 32
    assert {key: unit["minutes"] for key, unit in units.items()} == {
        key: row["upper_elapsed_minutes"] for key, row in records.items()}
    row = records["rank1/rep0"]
    row["upper_elapsed_minutes"] = math.nextafter(row["upper_elapsed_minutes"], math.inf)
    monkeypatch.setitem(bounds, case.name, records)
    with pytest.raises(ValueError, match="Incomplete elapsed bound evidence for expert_replicas_overlap rank1/rep0"):
        timing.unit_contract(case, version)


def overlap_capture(modules, row):
    expected = row["expected"]
    layout = expected["ddp_bucket_layout"]
    events = [{**bucket, "timing_domain": "metadata_only", "metadata_only": True,
        "status": "completed"} for bucket in layout]
    samples = []
    for ordinal in range(15):
        measured = ordinal >= 5
        timed = row["mode"] in ("on", "on_nvtx")
        samples.append({"ordinal": ordinal, "measured": measured,
            "forward_count": 4, "backward_count": 4, "optimizer_count": 1,
            "commands": coarse_commands(row, ordinal - 5) if measured else [],
            "gradient_bucket_events": events if measured and timed else []})
    reductions = [{"ordinal": ordinal, "collectives": [
        {"local_input_exact": True, "output_exact": True,
         "ddp_bucket_metadata": bucket} for bucket in layout]}
        for ordinal in range(15)]
    counts = {**expected["coarse_per_measured_step"], **expected["pp_per_measured_step"]}
    if row["mode"] in ("on", "on_nvtx"):
        counts["ddp_grad_comm"] = expected["ddp_grad_comm_per_measured_step"]
    traces = [fixture_line(row, name, step * count + i) for step in range(10)
              for name, count in counts.items() for i in range(count)]
    verdict = {"case": "dense_overlap", "rank": row["rank"], "passed": True,
        "execution_completed": True, "timing_mode": row["mode"], "warmup_steps": 5,
        "recorded_steps": 15, "pipeline_receives": 60, "reductions": reductions,
        "samples": samples}
    return verdict, traces


def test_overlap_matrix_uses_published_layout_and_formal_protocol(modules, monkeypatch, tmp_path):
    case = modules.cases.get_case("dense_overlap")
    business = overlap_business(case)
    matrix = {"commands": [row for rank in range(case.world) for row in
                           modules.timing.rank_commands("/matrix", rank, case, business)]}
    with pytest.raises(ValueError, match="estimate"):
        modules.timing.prepare_matrix(case, "new")
    for rank in range(4):
        rows = [row for row in matrix["commands"] if row["rank"] == rank]
        assert [(row["repetition"], row["mode"]) for row in rows] == [
            (repetition, mode) for repetition in range(3) for mode in modules.timing.MODES]
        assert all(row["command"][row["command"].index("--case") + 1] == case.name for row in rows)
        assert all(row["expected"]["ddp_grad_comm_per_measured_step"] ==
            (1 if row["mode"] in ("on", "on_nvtx") else 0) for row in rows)
        assert all(row["expected"]["ddp_grad_comm_records"] ==
            (10 if row["mode"] in ("on", "on_nvtx") else 0) for row in rows)


@pytest.mark.parametrize("mode", ("off", "on", "nvtx", "on_nvtx"))
def test_overlap_fake_capture_counts_native_bucket_events_and_rejects_mismatch(modules, mode):
    case = modules.cases.get_case("dense_overlap")
    business = overlap_business(case)
    row = next(row for row in modules.timing.rank_commands("/matrix", 0, case, business)
               if row["mode"] == mode)
    verdict, traces = overlap_capture(modules, row)
    result = modules.timing.validate_capture(verdict, row, traces)
    assert result["strict_reductions"] == 15
    assert result["trace_name_counts"].get("ddp_grad_comm", 0) == row["expected"]["ddp_grad_comm_records"]

    broken = copy.deepcopy(verdict)
    if mode in ("on", "on_nvtx"):
        broken["samples"][5]["gradient_bucket_events"].clear()
    else:
        broken["reductions"][0]["collectives"][0]["ddp_bucket_metadata"]["bucket_id"] = 1
    with pytest.raises(ValueError):
        modules.timing.validate_capture(broken, row, traces)


@pytest.mark.parametrize("policy", ("overlap", "dense"))
def test_state_comparison_excludes_reduced_pre_dp_observation_only_for_overlap(modules, policy):
    fields = ("iteration", "forward_count", "backward_count", "finalization_count",
        "optimizer_count", "batches", "pipeline", "rng_before_step", "pre_dp_grads",
        "post_dp_grads", "grads_before_optimizer", "optimizer", "optimizer_state",
        "model_weights_after_optimizer", "scheduler_before_step", "collective_count", "rng_after_step")
    initial = {"parameter_shapes": [], "optimizer_initial_state": {}, "scheduler_initial_state": {},
        "gradient_scaling_factors": [], "shared_weights": [], "initial_rng_state": {}}
    reference_step = {name: [] for name in fields}
    candidate_step = copy.deepcopy(reference_step)
    candidate_step["pre_dp_grads"] = ["reduced"]
    reference = dict(initial, execution_completed=True, steps=[reference_step])
    candidate = dict(initial, execution_completed=True, steps=[candidate_step])
    case = "dense_overlap" if policy == "overlap" else "dense"
    result = modules.fake.compare_work(reference, candidate, case)
    assert result["exact"] is (policy == "overlap")
    if policy == "overlap":
        assert result["excluded_state_fields"] == ["pre_dp_grads"]
        assert result["state_comparison_policy"] == \
            "pre_dp_grads_observational_native_capture_waits_for_bucket_reductions"


@pytest.mark.parametrize("valid", (True, False))
def test_overlap_worker_requires_exact_strict_state_preflight(modules, tmp_path, monkeypatch, valid):
    business, audit = strict_reports(modules, "dense_overlap", 0)
    business["comparison"]["steps"][4]["exact"] = valid
    if valid:
        modules.worker.strict_verdict(modules.cases.get_case("dense_overlap"), 0, business, audit)
    else:
        with pytest.raises(ValueError, match="did not exactly match"):
            modules.worker.strict_verdict(modules.cases.get_case("dense_overlap"), 0, business, audit)


def receipt(directory, filename, name, gpu, terminal=None):
    value = {"name": name, "gpu": gpu}
    if terminal:
        value["terminal"] = {"phase": terminal}
    (directory / filename).write_text(json.dumps(value))


def platform(phases, nodes=None):
    calls = []

    def read(client, name, replicas=False):
        calls.append((name, replicas))
        job = {"status": {"phase": phases[name]}}
        return job, [{"status": {"nodeName": node}} for node in (nodes or {}).get(name, [])] if replicas else []

    return read, calls


def test_receipt_accounting_skips_terminal_and_deduplicates(modules, tmp_path):
    receipt(tmp_path, "a.json", "complete", 8, "Succeeded")
    receipt(tmp_path, "b.json", "pending", 2)
    receipt(tmp_path, "c.json", "starting", 1)
    receipt(tmp_path, "d.json", "running", 4)
    receipt(tmp_path, "e.json", "running", 4)
    receipt(tmp_path, "f.json", "live_terminal", 8)
    receipt(tmp_path, "g.json", "cpu", 0)
    read, calls = platform({"pending": "Pending", "starting": "Starting", "running": "Running", "live_terminal": "Failed"},
                           {"pending": ["node-a"], "starting": ["node-b"], "running": ["node-c"]})
    audit = modules.launcher.account_gpus(None, tmp_path, reader=read)
    assert audit["aggregate_task_gpu"] == 8 and not audit["blockers"]
    assert not any(name in ("complete", "cpu") for name, unused in calls)
    assert Counter(name for name, replicas in calls if not replicas)["running"] == 1
    assert audit["excluded_nodes"] == ["node-a", "node-b", "node-c"]
    assert audit["absent_jobs"] == []


def test_worktree_gpu_inventory_counts_and_excludes_sibling(modules, monkeypatch, tmp_path):
    roots = [tmp_path / 'current', tmp_path / 'sibling checkout']
    relative = Path('task_memory/task')
    current, sibling = [root / relative for root in roots]
    current.mkdir(parents=True)
    sibling.mkdir(parents=True)
    monkeypatch.setattr(modules.timing, 'ROOT', roots[0])
    monkeypatch.setattr(modules.timing, 'TASK', current)

    def listing(command):
        assert command == ['git', '-C', str(roots[0]), 'worktree', 'list', '--porcelain']
        return ''.join(f'worktree {root}\nHEAD abc\n\n' for root in roots).encode()

    monkeypatch.setattr(modules.launcher.subprocess, 'check_output', listing)
    receipt(sibling, 'cp1.json', 'cp1', 2)
    read, calls = platform({'cp1': 'Running', 'unbound': 'Pending'}, {'cp1': ['cp1-node'], 'unbound': []})
    audit = modules.launcher.account_gpus(None, current, requested=4, reader=read)
    assert audit['known_active_task_gpu'] == 2 and audit['aggregate_task_gpu'] == 6
    assert audit['excluded_nodes'] == ['cp1-node'] and not audit['blockers']
    assert modules.launcher.receipt_roots(sibling) == [current, sibling]
    assert modules.launcher.account_gpus(None, sibling, requested=4, reader=read)['aggregate_task_gpu'] == 6

    reservation = sibling / "new_submission.json"
    reservation.write_text(json.dumps({"reservation": True, "gpu": 1}))
    reserved = modules.launcher.account_gpus(None, current, reader=read)
    assert reserved["aggregate_task_gpu"] is None
    with pytest.raises(ValueError, match="Outstanding unbound GPU reservation"):
        modules.launcher.require_admission(reserved)
    reservation.write_text(json.dumps({"name": None, "gpu": 1}))  # Historical failures before reservation.

    receipt(current, 'copy.json', 'cp1', 2)
    receipt(sibling, 'unbound.json', 'unbound', 3)
    calls.clear()
    audit = modules.launcher.account_gpus(None, current, requested=4, reader=read)
    assert audit['aggregate_task_gpu'] == 9 and audit['excluded_nodes'] == ['cp1-node']
    assert calls.count(('cp1', False)) == calls.count(('cp1', True)) == 1
    assert len(audit['resource_jobs']['cp1']['receipts']) == 2
    with pytest.raises(ValueError, match=r'unbound.*Task ceiling exceeded: 5 active \+ 4 requested'):
        modules.launcher.require_admission(audit)


def test_nine_gpus_refused(modules, tmp_path):
    receipt(tmp_path, "job.json", "busy", 8)
    read, unused = platform({"busy": "Running"}, {"busy": ["node-a", "node-b"]})
    audit = modules.launcher.account_gpus(None, tmp_path, reader=read)
    assert audit["aggregate_task_gpu"] == 9
    with pytest.raises(ValueError, match="8 active.*1 requested"):
        modules.launcher.require_admission(audit)


@pytest.mark.parametrize("phase", ("Pending", "Starting", "Running"))
@pytest.mark.parametrize("nodes", ([], [None], ["bound", None]))
def test_unbound_task_job_refused(modules, tmp_path, phase, nodes):
    receipt(tmp_path, "job.json", "unbound", 4)
    read, unused = platform({"unbound": phase}, {"unbound": nodes})
    audit = modules.launcher.account_gpus(None, tmp_path, reader=read)
    assert audit["aggregate_task_gpu"] == 5
    with pytest.raises(ValueError, match="unbound"):
        modules.launcher.require_admission(audit)


def test_absent_jobs_count_zero_but_other_query_errors_refuse(modules, tmp_path):
    receipt(tmp_path, "job.json", "deleted", 4)
    receipt(tmp_path, "duplicate.json", "deleted", 4)
    historical = {path.name: path.read_text() for path in tmp_path.iterdir()}

    class NotFoundException(Exception):
        status = 404

    class Forbidden(Exception):
        status = 403

    for disappears_during_replica_query in (False, True):
        def read(client, name, replicas=False):
            if disappears_during_replica_query and not replicas:
                return {"status": {"phase": "Running"}}, []
            raise NotFoundException()

        audit = modules.launcher.account_gpus(None, tmp_path, reader=read)
        modules.launcher.require_admission(audit)
        assert audit["known_active_task_gpu"] == 0 and audit["aggregate_task_gpu"] == 1
        assert audit["absent_jobs"] == ["deleted"] and audit["excluded_nodes"] == []
        assert audit["resource_jobs"]["deleted"]["absent"]
        assert not audit["resource_jobs"]["deleted"]["active"]
        assert "query_error" not in audit["resource_jobs"]["deleted"]

    for error in (Forbidden(), TimeoutError()):
        def read(*args, **kwargs):
            raise error

        audit = modules.launcher.account_gpus(None, tmp_path, reader=read)
        assert audit["aggregate_task_gpu"] is None and audit["absent_jobs"] == []
        with pytest.raises(ValueError, match="Cannot establish live phase/nodes"):
            modules.launcher.require_admission(audit)
    assert historical == {path.name: path.read_text() for path in tmp_path.iterdir()}


def test_malformed_receipt_is_fail_closed_but_unrelated_profile_is_not(modules, tmp_path):
    (tmp_path / "profile.json").write_text('{"latency": Na')
    audit = modules.launcher.account_gpus(None, tmp_path)
    assert not audit["blockers"] and audit["ignored_malformed_nonreceipt_json"] == ["profile.json"]
    (tmp_path / "receipt.json").write_text('{"name":"job", "gpu":')
    audit = modules.launcher.account_gpus(None, tmp_path)
    assert audit["aggregate_task_gpu"] is None
    with pytest.raises(ValueError, match="Malformed"):
        modules.launcher.require_admission(audit)


@pytest.mark.parametrize("failure", ("get_batch", "loss_func", "warmup", "reduction", "receives", "pp", "duration"))
def test_strict_command_checks_refuse_bad_capture(modules, failure):
    row = modules.timing.rank_commands("/example", 2)[1]
    verdict, lines = capture(row)
    if failure in ("get_batch", "loss_func"):
        index = next(index for index, command in enumerate(verdict["samples"][5]["commands"]) if command["name"] == failure)
        verdict["samples"][5]["commands"].pop(index)
    elif failure == "warmup":
        verdict["samples"][0]["commands"] = [{"name": "get_batch", "duration_ms": 1.0}]
    elif failure == "reduction":
        verdict["reductions"][10]["collectives"][0]["output_exact"] = False
    elif failure == "receives":
        verdict["pipeline_receives"] = 59
    elif failure == "pp":
        lines.pop()
    elif failure == "duration":
        verdict["samples"][5]["commands"][0]["duration_ms"] = float("nan")
    with pytest.raises(ValueError):
        modules.timing.validate_capture(verdict, row, lines)


@pytest.mark.parametrize("failure", (None, "returncode", "profile", "coarse"))
def test_worker_fresh_processes_and_failure_receipts(modules, tmp_path, monkeypatch, failure):
    rows = modules.timing.rank_commands(tmp_path / "cloud", 0)
    report = {"commands": [dict(row, verdict="NOT_RUN", returncode=None) for row in rows]}
    observed, snapshots = [], []
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setenv("TMPDIR", str(temporary))

    def runner(command, **kwargs):
        row = rows[len(observed)]
        observed.append((command, kwargs["env"]["TMPDIR"]))
        assert kwargs["cwd"] == modules.timing.TARGET
        assert command == row["command"]
        if failure == "returncode" and len(observed) == 2:
            kwargs["stdout"].write("injected failure\n")
            return SimpleNamespace(returncode=17)
        directory = Path(row["output_directory"])
        directory.mkdir()
        verdict, lines = capture(row)
        if failure == "coarse" and len(observed) == 2:
            verdict["samples"][5]["commands"].pop()
        Path(row["rank_business"]).write_text(json.dumps(verdict))
        Path(row["trace"]).write_text("\n".join(lines) + "\n")
        if row["profile"] and failure != "profile":
            Path(row["profile"]).write_bytes(b"nonempty profile")
        return SimpleNamespace(returncode=0)

    code = modules.worker.run_commands(rows, report, lambda: snapshots.append(copy.deepcopy(report)), runner)
    if failure:
        expected_runs = 3 if failure == "profile" else 2
        assert len(observed) == expected_runs
        assert code == (17 if failure == "returncode" else 1)
        assert report["commands"][expected_runs - 1]["verdict"] == "FAIL"
        assert all(row["verdict"] == "NOT_RUN" for row in report["commands"][expected_runs:])
        assert not report["passed"]
    else:
        assert code == 0 and report["passed"] and report["execution_completed"]
        assert len(observed) == 12 and all(row["verdict"] == "PASS" for row in report["commands"])
    assert [directory for unused, directory in observed] == [str(temporary / f"{ordinal:02d}") for ordinal in range(len(observed))]
    assert snapshots[-1] == report
    assert all(Path(row["log"]).is_file() for row in report["commands"] if row["verdict"] != "NOT_RUN")


def test_recursive_task_module_freeze(modules, tmp_path):
    found = modules.timing.task_module_sources([INTEGRATION / "target_dense_fake_work.py"])
    assert {"target_dense_fake_work.py", "target_dense_replay.py", "capture_target_native.py",
            "dense_reduction_replay.py", "target_work_audit.py", "audit_old_dense_work.py"} <= {path.name for path in found}
    source = tmp_path / "source.py"
    source.write_text("value = 1\n")
    hashes = {str(source): modules.timing.sha256(source)}
    assert all(modules.timing.verify_hashes(hashes).values())
    source.write_text("value = 2\n")
    assert not all(modules.timing.verify_hashes(hashes).values())
    source.chmod(0o600)
    with pytest.raises(ValueError, match="world-readable"):
        modules.timing.verify_readable([source])


def test_release_verifies_live_container_and_source_freeze(modules, tmp_path):
    source = tmp_path / "source.py"
    source.write_text("frozen\n")
    matrix = tmp_path / "matrix.json"
    matrix.write_text("{}")
    receipt_value = {"name": "job", "terminal": {"phase": "Succeeded"}, "image": "qualified-image",
                     "expected_nfs": "qualified-nfs", "source_hashes_unchanged": True,
                     "source_sha256": {str(source): modules.timing.sha256(source)},
                     "matrix": str(matrix), "matrix_sha256": modules.timing.sha256(matrix)}
    container = {"restartCount": 0, "state": {"terminated": {"exitCode": 0}}}

    def read(*args, **kwargs):
        return {"metadata": {"uid": "uid"}, "status": {"phase": "Succeeded"},
                "spec": {"image": "qualified-image", "mount": "qualified-nfs"}}, [
                    {"status": {"containerStatuses": [container]}}]

    assert modules.release.verify_release(None, receipt_value, 0, read)["replica_exit_codes"] == [0]
    container["restartCount"] = 1
    with pytest.raises(ValueError, match="zero restarts"):
        modules.release.verify_release(None, receipt_value, 0, read)
    container["restartCount"] = 0
    source.write_text("changed")
    with pytest.raises(ValueError, match="freeze changed"):
        modules.release.verify_release(None, receipt_value, 0, read)


def test_template_exclusions_preserve_every_term_and_restore_original(modules):
    excluded = ["occupied-a", "occupied-b"]
    h800 = {"key": "gpu", "operator": "In", "values": ["H800"]}
    required = {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {
        "nodeSelectorTerms": [
            {"matchExpressions": [h800], "matchFields": [{"key": "metadata.name", "operator": "In", "values": ["allowed"]}]},
            {"matchExpressions": [h800, {"key": "zone", "operator": "In", "values": ["east"]}]}]}}}

    class Task:
        def to_k8s_template(self, marker):
            assert marker == "forwarded"
            return {"positiveTags": ["H800"], "template": {"spec": {"affinity": copy.deepcopy(required)}}}

    original_template = Task.to_k8s_template
    baseline = Task().to_k8s_template("forwarded")
    with modules.launcher.excluded_node_templates(Task, []):
        assert Task.to_k8s_template is original_template
        assert Task().to_k8s_template("forwarded") == baseline
    with modules.launcher.excluded_node_templates(Task, excluded):
        payload = Task().to_k8s_template(marker="forwarded")
        assert payload["positiveTags"] == ["H800"]
        affinity = payload["template"]["spec"]["affinity"]
        assert modules.launcher.exclusions_serialized(affinity, excluded)
        terms = affinity["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
        originals = required["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
        for term, original in zip(terms, originals):
            assert term["matchExpressions"] == original["matchExpressions"]
            assert term["matchFields"] == original.get("matchFields", []) + [
                {"key": "metadata.name", "operator": "NotIn", "values": [node]} for node in excluded]
    assert Task.to_k8s_template is original_template
    with pytest.raises(RuntimeError, match="injected"):
        with modules.launcher.excluded_node_templates(Task, excluded):
            raise RuntimeError("injected")
    assert Task.to_k8s_template is original_template
    assert not modules.launcher.exclusions_serialized({}, excluded)
    assert modules.launcher.exclusions_serialized({}, [])
    terms.append({"matchExpressions": [h800]})
    assert not modules.launcher.exclusions_serialized(affinity, excluded)
    terms.pop()
    terms[-1]["matchFields"][-1]["values"] = ["occupied-a"]
    assert not modules.launcher.exclusions_serialized(affinity, excluded)
    terms[-1]["matchFields"][-2:] = [{"key": "metadata.name", "operator": "NotIn", "values": excluded}]
    assert not modules.launcher.exclusions_serialized(affinity, excluded)


def qwen_overlap_prerequisites(modules, monkeypatch, task, case=None):
    timing = modules.timing
    case = case or modules.cases.get_case("expert_replicas_overlap")
    monkeypatch.setattr(timing, "TASK", task)
    target = task / "target"
    target.mkdir()
    monkeypatch.setattr(timing, "TARGET", target)
    source_hashes = {}
    for name in ("native", "cpu", "qualification", "readiness"):
        # Every real receipt freezes both the immutable target and the producing harness.
        sources = (target / f"{name}.py", task / f"{name}.py")
        for source in sources:
            source.write_text(f"# {name} {source.parent.name}\n")
        source_hashes[name] = {str(source): timing.sha256(source) for source in sources}
    business = qwen_overlap_business(case)
    arguments = modules.cases.training_arguments(case, None)
    business.update(source_hashes_unchanged=True, total_rank_steps=case.world * 15,
        deterministic_backward=case.deterministic_backward,
        configuration_report=str(case.configuration),
        commands=[{"case": case.name, "training_arguments": arguments}])
    reductions = []
    unique_buckets = {json.dumps(bucket, sort_keys=True): bucket
        for rank in business["ranks"] for bucket in rank["bucket_layout"]}
    for step in range(15):
        for ordinal, bucket in enumerate(unique_buckets.values()):
            reductions.append({"step": step, "ordinal": ordinal,
                "members": bucket["group_ranks"], "ddp_bucket_metadata": bucket})
    docs = {
        "native_business": business,
        "native_submission": {"case": case.name, "freeze_released": True, "owner_exit_code": 0,
            "source_hashes_unchanged": True,
            "source_release_evidence": {"fixture": "qwen-overlap"},
            "terminal": {"phase": "Succeeded"}, "image": modules.cases.IMAGE,
            "source_sha256": source_hashes["native"],
            "command": ["/bin/bash", "-c", "exec native"]},
        "qualification_submission": {"case": case.name, "freeze_released": True, "owner_exit_code": 0,
            "source_hashes_unchanged": True,
            "source_release_evidence": {"fixture": "qwen-overlap"},
            "terminal": {"phase": "Succeeded"}, "image": modules.cases.IMAGE,
            "source_sha256": source_hashes["qualification"]},
        "qualification": {"passed": True, "execution_completed": True, "case": case.name,
            "ranks": case.world, "steps": 15, "total_rank_steps": case.world * 15,
            "native_directory": str(case.native_directory()),
            "source_sha256": {path: digest for path, digest in source_hashes["qualification"].items()
                              if not Path(path).is_relative_to(target)}, "reductions": reductions},
        "native_verified": {"passed": True},
        "cpu_qualification": {"passed": True, "execution_completed": True, "case": case.name,
            "target_source": str(target), "arguments": arguments, "source_sha256": source_hashes["cpu"]},
        "readiness": {"passed": True, "execution_completed": True, "case": case.name,
            "capture_fixture": {"passed": True}, "bucket_fixture": {"passed": True},
            "dense_replay": {"passed": True, "cases": [{"passed": True}]},
            "parallel_replay": {"passed": True, "timed_parallel_replay_boundaries_exact": 40,
                "timed_parallel_metadata_records": 40}, "source_sha256": source_hashes["readiness"]},
    }
    files = case.evidence(task)

    def save():
        files["native_business"].write_text(json.dumps(docs["native_business"]))
        docs["qualification"]["native_business_sha256"] = timing.sha256(files["native_business"])
        docs["native_verified"]["business_sha256"] = timing.sha256(files["native_business"])
        files["qualification"].write_text(json.dumps(docs["qualification"]))
        docs["qualification_submission"].update(
            qualification_report=str(files["qualification"].resolve()),
            qualification_sha256=timing.sha256(files["qualification"]))
        for key, value in docs.items():
            if key == "qualification":
                continue
            files[key].write_text(json.dumps(value))

    save()
    return case, files, docs, save


def test_prepare_qwen_overlap_matrix_uses_shared_complete_prerequisites(modules, monkeypatch, tmp_path):
    case, files, docs, _ = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path)
    monkeypatch.setattr(modules.timing, "source_paths", lambda *args: [files["native_business"]])
    monkeypatch.setattr(modules.timing, "verify_readable", lambda paths: None)
    evidence = modules.timing.prerequisites([files["native_business"]], case)
    with pytest.raises(ValueError, match="estimate"):
        modules.timing.prepare_matrix(case.name, "new")
    assert evidence["native_release_verified"]
    assert evidence["native_bucket_layouts"] == {str(rank): 3 if rank < 4 else 2 for rank in range(8)}
    assert all(len(evidence["bucket_collective_orders"][str(rank)]) == 15 for rank in range(8))
    assert evidence["training_arguments"] == docs["cpu_qualification"]["arguments"]


@pytest.mark.parametrize("failure", [
    "parallel_boundaries", "parallel_metadata", "native_image", "qualification_image",
    "native_source_unchanged", "rank_coverage", "native_verified_file", "native_verified_binding",
    "cpu_file", "cpu_arguments", "cpu_hash", "native_target_hash", "training_arguments",
    "deterministic_backward", "empty_layout", "duplicate_layout", "missing_bucket", "duplicate_bucket",
    "readiness_hash", "qualification_hash", "unmeasured_replay", "native_not_released", "qualification_not_released",
    "capture_seam", "gradient_bucket", "missing_readiness_target", "other_readiness_target",
])
def test_qwen_overlap_prerequisites_refuse_incomplete_evidence(modules, monkeypatch, tmp_path, failure):
    case, files, docs, save = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path)
    if failure == "parallel_boundaries":
        docs["readiness"]["parallel_replay"]["timed_parallel_replay_boundaries_exact"] = 39
    elif failure == "parallel_metadata":
        docs["readiness"]["parallel_replay"]["timed_parallel_metadata_records"] = 39
    elif failure.endswith("_image"):
        docs[failure.removesuffix("_image") + "_submission"]["image"] = "different"
    elif failure == "native_source_unchanged":
        docs["native_business"]["source_hashes_unchanged"] = False
    elif failure == "rank_coverage":
        docs["native_business"]["ranks"].pop()
    elif failure == "cpu_arguments":
        docs["cpu_qualification"]["arguments"] = []
    elif failure.endswith("_hash"):
        key = {"native_target_hash": "native_submission", "cpu_hash": "cpu_qualification",
               "readiness_hash": "readiness", "qualification_hash": "qualification_submission"}[failure]
        Path(next(path for path in docs[key]["source_sha256"]
                  if Path(path).is_relative_to(modules.timing.TARGET))).write_text("# changed\n")
    elif failure == "training_arguments":
        docs["native_business"]["commands"][0]["training_arguments"] = []
    elif failure == "deterministic_backward":
        docs["native_business"]["deterministic_backward"] = False
    elif failure == "empty_layout":
        docs["native_business"]["ranks"][0]["bucket_layout"] = []
    elif failure == "duplicate_layout":
        layout = docs["native_business"]["ranks"][0]["bucket_layout"]
        layout.append(copy.deepcopy(layout[0]))
    elif failure == "missing_bucket":
        docs["qualification"]["reductions"].pop()
    elif failure == "duplicate_bucket":
        docs["qualification"]["reductions"].append(copy.deepcopy(docs["qualification"]["reductions"][-1]))
    elif failure == "unmeasured_replay":
        docs["readiness"]["dense_replay"]["cases"] = []
    elif failure == "missing_readiness_target":
        sources = docs["readiness"]["source_sha256"]
        docs["readiness"]["source_sha256"] = {path: digest for path, digest in sources.items()
            if not Path(path).is_relative_to(modules.timing.TARGET)}
    elif failure == "other_readiness_target":
        docs["readiness"]["target_source"] = str(tmp_path / "other-checkout")
    elif failure == "capture_seam":
        docs["readiness"]["capture_fixture"]["passed"] = False
    elif failure == "gradient_bucket":
        docs["readiness"]["bucket_fixture"]["passed"] = False
    elif failure.endswith("_not_released"):
        docs[failure.removesuffix("_not_released") + "_submission"]["freeze_released"] = False
    save()
    if failure == "native_verified_file":
        files["native_verified"].unlink()
    elif failure == "native_verified_binding":
        files["native_verified"].write_text(json.dumps({"passed": True, "business_sha256": "stale"}))
    elif failure == "cpu_file":
        files["cpu_qualification"].unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        modules.timing.prerequisites([], case)



def test_qualification_sources_bind_lightweight_report_to_owner_execution_inventory(
        modules, monkeypatch, tmp_path):
    case, files, docs, _ = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path)
    owner, report = docs["qualification_submission"], docs["qualification"]
    assert not any(Path(path).is_relative_to(modules.timing.TARGET) for path in report["source_sha256"])
    selected = tmp_path / "selected-qualification.json"
    selected.write_bytes(files["qualification"].read_bytes())
    target, drift = modules.timing.require_qualification_sources(owner, report, selected)
    assert target and all(target.values())
    assert drift == {"refrozen": [], "unobserved": []}
    modules.timing.require_qualification_release(case, {**files, "qualification": selected}, owner, report,
        owner_report_path=files["qualification"], native_business_digest=report["native_business_sha256"])


@pytest.mark.parametrize("fault, message", [
    ("owner_report", "does not bind"), ("owner_digest", "does not bind"),
    ("selected_bytes", "does not bind"), ("report_object", "does not bind"),
    ("owner_case", "does not bind"), ("empty_provenance", "provenance is missing"),
    ("stale_provenance", "provenance is missing or stale"),
    ("unobserved_provenance", "not frozen"), ("different_provenance", "not frozen"),
    ("empty_inventory", "execution source manifest is empty"),
    ("missing_target", "target source manifest is empty"),
    ("changed_target", "target or immutable source changed"),
])
def test_qualification_source_contract_refuses_unbound_or_incomplete_evidence(
        modules, monkeypatch, tmp_path, fault, message):
    _, files, docs, _ = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path)
    owner, report = copy.deepcopy(docs["qualification_submission"]), copy.deepcopy(docs["qualification"])
    provenance = next(iter(report["source_sha256"]))
    if fault == "owner_report":
        owner.pop("qualification_report")
    elif fault == "owner_digest":
        owner.pop("qualification_sha256")
    elif fault == "owner_case":
        owner["case"] = "tensor_parallel"
    elif fault == "selected_bytes":
        # JSON equality cannot replace the producer's exact-byte binding.
        files["qualification"].write_text(files["qualification"].read_text() + "\n")
    elif fault == "report_object":
        report["steps"] = 2
    elif fault == "empty_provenance":
        report["source_sha256"] = {}
    elif fault == "stale_provenance":
        Path(provenance).write_text("# changed qualifier provenance\n")
    elif fault == "unobserved_provenance":
        owner["source_sha256"].pop(provenance)
    elif fault == "different_provenance":
        owner["source_sha256"][provenance] = "0" * 64
    elif fault == "empty_inventory":
        owner.pop("source_sha256")
    elif fault == "missing_target":
        owner["source_sha256"] = dict(report["source_sha256"])
    elif fault == "changed_target":
        target = next(path for path in owner["source_sha256"]
                      if Path(path).is_relative_to(modules.timing.TARGET))
        Path(target).write_text("# changed immutable target\n")
    if fault == "empty_provenance":
        files["qualification"].write_text(json.dumps(report))
        owner["qualification_sha256"] = modules.timing.sha256(files["qualification"])
    submitted = {path: modules.timing.sha256(path) for path in docs["qualification_submission"]["source_sha256"]}
    with pytest.raises(ValueError, match=message):
        modules.timing.require_qualification_sources(owner, report, files["qualification"], submitted)


def test_qualification_owner_execution_drift_requires_complete_refreeze(
        modules, monkeypatch, tmp_path):
    _, files, docs, _ = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path)
    owner, report = docs["qualification_submission"], docs["qualification"]
    dependency = tmp_path / "worker_dependency.py"
    dependency.write_text("# qualification execution dependency\n")
    owner["source_sha256"][str(dependency)] = modules.timing.sha256(dependency)
    dependency.write_text("# changed execution dependency\n")
    with pytest.raises(ValueError, match="complete refreeze"):
        modules.timing.require_qualification_sources(owner, report, files["qualification"])
    submitted = {path: modules.timing.sha256(path) for path in owner["source_sha256"]}
    _, drift = modules.timing.require_qualification_sources(owner, report, files["qualification"], submitted)
    assert drift == {"refrozen": [str(dependency)], "unobserved": []}
    assert str(dependency) not in report["source_sha256"]


@pytest.mark.parametrize("field, value", [
    ("freeze_released", False), ("owner_exit_code", 1),
    ("terminal", {"phase": "Failed"}), ("source_hashes_unchanged", False),
    ("source_release_evidence", None),
])
def test_qualification_source_contract_keeps_formal_release_requirements(
        modules, monkeypatch, tmp_path, field, value):
    case, _, docs, save = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path)
    docs["qualification_submission"][field] = value
    save()
    with pytest.raises(ValueError, match="qualification release is incomplete"):
        modules.timing.prerequisites([], case)

def test_overlap_prerequisites_require_a_complete_refreeze_for_moved_harness_source(
        modules, monkeypatch, tmp_path):
    case, files, docs, _ = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path)
    moved = next(path for path in docs["readiness"]["source_sha256"]
                 if not Path(path).is_relative_to(modules.timing.TARGET))
    Path(moved).write_text("# moved\n")
    with pytest.raises(ValueError, match="complete refreeze"):
        modules.timing.prerequisites([], case)
    paths = set().union(*(doc.get("source_sha256", {}) for doc in docs.values()))
    drift = modules.timing.prerequisites(paths, case)["harness_source_drift"]["readiness"]
    assert drift == {"refrozen": [moved], "unobserved": []}


def test_overlap_matrix_sources_include_readiness_freeze(modules, monkeypatch, tmp_path):
    case, files, docs, _ = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path)
    paths = modules.timing.source_paths(case)
    assert set(map(Path, docs["readiness"]["source_sha256"])) <= set(paths)
    assert files["native_verified"] in paths and files["cpu_qualification"] in paths
    assert INTEGRATION / "submit_target_dense_overlap_qualification.py" in paths
    assert set(map(Path, docs["qualification_submission"]["source_sha256"])) <= set(paths)


def test_overlap_qualification_plan_selects_family_and_freezes_ring(modules, monkeypatch, tmp_path):
    from dataclasses import replace
    launcher = importlib.import_module("submit_target_dense_overlap_qualification")
    case = replace(modules.cases.get_case("expert_replicas_overlap"), name="next_qwen_overlap")
    monkeypatch.setitem(modules.cases.CASES, case.name, case)
    configuration = tmp_path / "next.json"
    original = json.loads(case.configuration.read_text())
    original["case"] = case.name
    configuration.write_text(json.dumps(original))
    case = replace(case, configuration=configuration)
    monkeypatch.setitem(modules.cases.CASES, case.name, case)
    case, files, _, _ = qwen_overlap_prerequisites(modules, monkeypatch, tmp_path, case)
    # Preparation refuses previously published qualification outputs.
    files["qualification"].unlink()
    files["qualification_submission"].unlink()
    ring = tmp_path / "ring.json"
    ring.write_text(json.dumps({"groups": []}))
    monkeypatch.setattr(modules.timing, "verify_readable", lambda paths: None)
    with pytest.raises(ValueError, match="four-member data-parallel"):
        launcher.prepare_plan(case.name)
    plan = launcher.prepare_plan(case.name, ring_schedule=ring)
    command = plan["command"]
    assert Path(command[2]).name == "qualify_target_qwen_operands.py"
    assert command[command.index("--case") + 1] == case.name
    assert command[command.index("--native-directory") + 1] == str(case.native_directory())
    assert command[command.index("--ring-schedule") + 1] == str(ring)
    assert command[command.index("--threads") + 1] == "16"
    assert str(ring) in plan["source_sha256"]
    assert command[2] in plan["source_sha256"]


@pytest.mark.parametrize("case_name, family_probes", [
    ("dense_overlap", ("probe_target_dense_replay.py",)),
    ("expert_replicas_overlap", ("probe_target_qwen_parallel_replay.py", "probe_target_qwen_overlap_replay.py")),
])
def test_overlap_readiness_freezes_executed_probes_and_transitive_imports(modules, case_name, family_probes):
    readiness = importlib.import_module("prepare_target_dense_overlap_timing_cpu")
    # Both registered overlap families run two pipeline stages, so both execute the capture seam and
    # gradient bucket probes and both freeze them next to their own family probes.
    probes = [INTEGRATION / name for name in ("prepare_target_overlap_cpu.py", "probe_target_capture.py",
        "probe_target_gradient_buckets.py", *family_probes)]
    paths = set(readiness.source_paths(modules.cases.get_case(case_name), Path("/absent"), probes))
    assert set(probes) <= paths
    assert {INTEGRATION / name for name in ("target_reduction_capture.py", "capture_target_native.py")} <= paths
    assert ROOT / "megatron-sim-engine/src/core/simu_engine.py" in paths


@pytest.mark.parametrize("pad", [False, True])
def test_overlap_readiness_refuses_missing_capture_cell_even_if_padded(modules, pad):
    readiness = importlib.import_module("prepare_target_dense_overlap_timing_cpu")
    rows = [dict(record_overlap_events=flag, timing_mode=mode, stage=stage)
            for flag, mode, stage in product((False, True), modules.timing.MODES, (0, 1))]
    report = dict(passed=True, execution_completed=True, cases=rows)
    readiness.capture_fixture_ready(report)
    rows.remove(dict(record_overlap_events=True, timing_mode="off", stage=1))
    if pad:
        rows.append(rows[0])
    with pytest.raises(ValueError, match=r"missing .*True, 'off', 1"):
        readiness.capture_fixture_ready(report)


def test_readiness_preserves_child_digests_and_rejects_drift(modules, monkeypatch, tmp_path):
    readiness = importlib.import_module("prepare_target_dense_overlap_timing_cpu")
    monkeypatch.setattr(modules.timing, "verify_readable", lambda paths: None)
    helper = tmp_path / "helpers_cpp.so"
    helper.write_bytes(b"observed by child")
    child = {"source_sha256": {str(helper): modules.timing.sha256(helper)}}
    assert readiness.source_manifest([], [child]) == child["source_sha256"]
    helper.write_bytes(b"changed after child ran")
    with pytest.raises(ValueError, match="changed during preparation"):
        readiness.source_manifest([], [child])
    with pytest.raises(ValueError, match="different digests"):
        readiness.source_manifest([helper], [child])


@pytest.mark.parametrize("case_name", ["dense", "dense_overlap"])
def test_logical_rows_match_released_baseline_with_real_bucket_layouts(modules, monkeypatch, case_name):
    import hashlib
    import subprocess
    from datetime import datetime, timezone

    native_path = modules.timing.TASK / "target_dense_overlap_native_inputs_business_20261121b3inputsb.json"
    business = json.loads(native_path.read_text())
    assert {row["rank"]: len(row["bucket_layout"]) for row in business["ranks"]} == {0: 65, 1: 65, 2: 1, 3: 1}
    baseline = ModuleType("timing_d7c1fba")
    baseline.__file__ = str(INTEGRATION / "target_dense_timing_matrix.py")
    source = subprocess.check_output(["git", "show", "d7c1fba:tests/integration/megatron_fidelity/target_dense_timing_matrix.py"], cwd=ROOT)
    exec(compile(source, baseline.__file__, "exec"), baseline.__dict__)

    class FixedDatetime:
        @staticmethod
        def now(tz):
            return datetime(2026, 11, 24, tzinfo=timezone.utc)

    read_text = Path.read_text
    expected_path = modules.cases.get_case("dense_overlap").evidence(modules.timing.TASK)["native_business"]
    monkeypatch.setattr(Path, "read_text", lambda path, *args, **kwargs:
        json.dumps(business) if path == expected_path else read_text(path, *args, **kwargs))
    case = modules.cases.get_case(case_name)
    for rank in range(case.world):
        historical = baseline.rank_commands("/matrix", rank, case, business)
        for row in historical:
            if case_name == "dense":
                command = row["command"]
                native = command.index("--native-directory") + 1
                qualification = command.index("--qualification-report") + 1
                assert command[native] == str(baseline.NATIVE)
                assert command[qualification] == str(baseline.QUALIFICATION)
                command[native] = str(case.native_directory())
                command[qualification] = str(case.qualification_directory() / "qualification.json")
            expected = row["expected"]
            if row["mode"] in ("on", "on_nvtx"):
                assert expected["coarse_per_measured_step"]["optimizer_step"] == 1
                expected["coarse_per_measured_step"]["optimizer_step"] = 3
                expected["coarse_records"] += 20
                expected["raw_records"] += 20
        assert historical == modules.timing.rank_commands("/matrix", rank, case, business)
    with pytest.raises(ValueError, match="estimate"):
        modules.timing.prepare_matrix(case, "new")


def strict_reports(modules, case, rank):
    # Use the workload's actual field comparison; the fixture has no GPU tensors.
    fields = ("iteration", "forward_count", "backward_count", "finalization_count", "optimizer_count", "batches",
              "pipeline", "rng_before_step", "pre_dp_grads", "post_dp_grads", "grads_before_optimizer", "optimizer",
              "optimizer_state", "model_weights_after_optimizer", "scheduler_before_step", "collective_count", "rng_after_step")
    audit = dict.fromkeys(("parameter_shapes", "optimizer_initial_state", "scheduler_initial_state", "gradient_scaling_factors",
                           "shared_weights", "initial_rng_state"), [])
    audit.update(logical_rank=rank, execution_completed=True,
                 steps=[dict(dict.fromkeys(fields, []), iteration=i+1) for i in range(15)])
    return {"case": case, "rank": rank, "execution_completed": True, "passed": True, "recorded_state_steps": 15,
            "comparison": modules.fake.compare_work(audit, audit, case)}, audit


def serialized_unit(command, excluded):
    from target_timing_cases import IMAGE
    import target_dense_timing_matrix as timing
    return {"replicas": 1, "positiveTags": ["H800"], "template": {"spec": {
        "containers": [{"image": IMAGE, "mounts": list(timing.phase_m_mounts()),
            "resources": {"limits": {"cpu": 8, "nvidia.com/gpu": 1, "memory": "128000Mi"}}}],
        "affinity": {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {"nodeSelectorTerms": [
            {"matchFields": [dict(key="metadata.name", operator="NotIn", values=[node]) for node in excluded]}]}}}},
        "metadata": {"annotations": {"mount.brainpp.cn/juicefs": ";".join(
            mount.removeprefix("juicefs+") for mount in timing.phase_m_mounts())}}}}


@pytest.fixture
def replay(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    timing = importlib.import_module("target_dense_timing_matrix")
    cases = importlib.import_module("target_timing_cases")
    launch = importlib.import_module("submit_target_dense_timing_matrix")
    admission = importlib.import_module("target_timing_admission")
    worker = importlib.import_module("run_target_dense_timing_matrix")
    seal = importlib.import_module("release_target_dense_timing_matrix")
    protocol = importlib.import_module("target_timing_release")
    fake = importlib.import_module("target_dense_fake_work")
    cloud, task = tmp_path / "cloud", tmp_path / "owners"
    task.mkdir()
    monkeypatch.setattr(timing, "TASK", task)
    monkeypatch.setattr(timing, "CLOUD", cloud)
    monkeypatch.setattr(cases, "CLOUD", cloud)
    case = cases.get_case("dense_te_cp1")
    files = case.evidence(task)
    native = {k: task / f"{case.prefix}_native_timing_{k}_{case.native_timing_marker}.json"
              for k in ("submission", "plan", "business", "verified")}
    capture_sources = [ROOT / "megatron/profiler" / name for name in ("core020_capture.py", "cmd.py")]
    capture_hashes = {str(path): timing.sha256(path) for path in capture_sources}
    for path in native.values():
        timing.write_json(path, {"image": cases.IMAGE, "source_sha256": capture_hashes})
    timing.write_json(files["native_submission"], {"image": cases.IMAGE, "command": ["bash", "-c", "exec recorded"]})
    states, ranks = [], []
    for rank in range(case.world):
        audit = cloud / f"original{rank}.json"
        audit.parent.mkdir(exist_ok=True)
        audit.write_text(str(rank))
        init = cloud / f"init{rank}"
        init.write_bytes(bytes([rank]))
        state = {"path": str(init), "bytes": 1}
        states.append(dict(state, rank=rank, mtime_ns=init.stat().st_mtime_ns, model_optimizer_rng_scheduler_exact=True))
        ranks.append({"initial_state": state, "rank": rank, "report": str(audit), "report_sha256": timing.sha256(audit)})
    timing.write_json(files["native_business"], {"ranks": ranks})
    timing.write_json(files["qualification"], {"initial_states": states})
    for path, source in ((case.native_directory() / "business.json", files["native_business"]),
                         (case.qualification_directory() / "qualification.json", files["qualification"])):
        path.parent.mkdir(parents=True)
        path.write_bytes(source.read_bytes())
    sources = [*native.values(), *capture_sources, files["native_submission"], files["native_business"], files["qualification"]]
    monkeypatch.setattr(timing, "source_paths", lambda *_: sources)
    monkeypatch.setattr(timing, "task_module_sources", lambda *_: set())
    monkeypatch.setattr(timing, "replay_retry_prerequisites", lambda *_: (sources, {"native_timing_reference": {
        "marker": case.native_timing_marker, **{k: str(p) for k, p in native.items()}}}))
    monkeypatch.setattr(timing, "verify_readable", lambda *_: None)
    monkeypatch.setattr(worker, "socket_path", lambda p: "socket")
    plan = timing.prepare_matrix(case, "fresh")
    resources = admission.plan_resource_identity(plan, "replay_unit")
    test_authorization = {"approval_sha256": "a" * 64, "plan_sha256": admission.canonical_sha256(plan),
        "stage": "replay_unit", "resources": resources, "max_concurrent_gpu": 8,
        "max_submission_count": 256, "max_gpu_minutes": 1000000, "max_cpu_minutes": 10000000,
        "max_storage_bytes": 1000000000, "gpu": resources["gpu"], "gpu_minutes": 1,
        "cpu_minutes": resources["cpu"], "storage_bytes": 1, "max_elapsed_minutes": 1}
    monkeypatch.setattr(launch, "reserve_staged_budget", lambda *args, **kwargs: dict(test_authorization))
    monkeypatch.setattr(launch, "require_staged_budget", lambda *args, **kwargs: dict(test_authorization))
    path = task / f"{case.prefix}_timing_plan_fresh.json"
    timing.write_json(path, plan)
    def opened():
        return protocol.MatrixRelease(path, timing.sha256(path), cloud=True)

    jobs = {}
    def reader(client, name, replicas=True):
        return jobs[name]

    def run(rank, unit, attempt=0, stop=False, reduction=False):
        release = opened()
        key = (rank, unit, attempt)
        name = f"job-{rank}-{unit}-{attempt}"
        node = "gpu-" + name
        directory, rows = protocol.attempt_rows(plan, *key)
        sub, owner = launch.reserve(release, key, None, reader, task, [task], serialized_unit)
        owner.update(name=name, uid=name + "-uid", replica=name + "-replica", replica_uid=name + "-replica-uid")
        window = {"startedAt": "2026-01-01T01:00:00Z", "finishedAt": "2026-01-01T01:10:00Z", "exitCode": int(stop)}
        phase = "Stopped" if stop else "Succeeded"
        spec = {"replicas": 1, "positiveTags": ["H800"], "template": {"spec": {"containers": [
                {"image": cases.IMAGE, "resources": {"limits": {"cpu": 8, "nvidia.com/gpu": 1, "memory": "128000Mi"}}}]}}}
        job = {"metadata": {"name": name, "uid": owner["uid"], "creationTimestamp": window["startedAt"]},
               "status": {"phase": phase, "finishTime": window["finishedAt"]}, "spec": {
                   "taskSpecs": {"default": spec}, "mounts": [owner["expected_nfs"], "/mnt/codesign-exp"]}}
        replicas = [{"uid": owner["replica_uid"], "name": owner["replica"], "status": {"nodeName": node,
            "startTime": window["startedAt"], "containerStatuses": [{"imageID": cases.IMAGE, "restartCount": 0,
                "state": {"terminated": window}}]}}]
        jobs[name] = job, replicas
        timing.write_json(sub, owner)
        place = {"node": node, "runtime": plan["policy"]["runtime"], "uuid": "GPU-00000000-0000-0000-0000-" +
                 f"{len(jobs):012x}", "pci_device_id": plan["policy"]["pci_device_id"], "memory": "80 GiB", "sm_clock": "test", "power_limit": "test"}
        directory.mkdir(parents=True)
        temporary = tmp_path / name
        temporary.mkdir()
        monkeypatch.setenv("TMPDIR", str(temporary))
        business = release.file("business", *key)
        work = {**release.identity(*key), **{k: owner[k] for k in ("uid", "replica_uid", "name", "replica", "loss", "dependency")},
                "placement": place, "initial_sha256": release.inputs(rank), "passed": False, "execution_completed": False,
                "commands": [dict(row, verdict="NOT_RUN", returncode=None) for row in rows]}
        def save():
            timing.write_json(business, work)
        sequence = iter(rows)
        def runner(argv, **kwargs):
            row = next(sequence)
            assert argv == row["command"]
            target = Path(row["rank_business"])
            target.parent.mkdir()
            if unit == "strict":
                verdict, audit = strict_reports(SimpleNamespace(fake=fake), case.name, rank)
                Path(row["audit"]).parent.mkdir()
                timing.write_json(row["audit"], audit)
            else:
                verdict, _ = capture(row)
                verdict["case"] = case.name
                if reduction:
                    verdict["reductions"][6]["collectives"][0]["output_exact"] = False
                lines = []
                for ordinal, sample in enumerate(verdict["samples"][5:]):
                    counts = Counter()
                    for cmd in sample["commands"]:
                        op = cmd["name"]
                        width = row["expected"]["coarse_per_measured_step"][op]
                        cmd["trace"] = fixture_line(row, op, ordinal * width + counts[op])
                        counts[op] += 1
                        lines.append(cmd["trace"])
                    for op, width in row["expected"]["pp_per_measured_step"].items():
                        lines.extend(pp_trace(case, rank, op, ordinal * width + i) for i in range(width))
                Path(row["trace"]).write_text("\n".join(lines))
                if row["profile"]:
                    Path(row["profile"]).write_bytes(b"profile")
            timing.write_json(target, verdict)
            return SimpleNamespace(returncode=0)
        if stop:
            work["commands"][0]["verdict"] = "RUNNING"
            log = Path(rows[0]["log"])
            log.parent.mkdir(exist_ok=True)
            log.write_text("interrupted")
            save()
        else:
            code = worker.run_commands(rows, work, save, runner, lambda: place)
            assert bool(code) == reduction, work.get("error", work["commands"][0].get("error"))
        owner.update(source_hashes_unchanged=True, owner_exit_code=int(stop or reduction), terminal={"phase": phase})
        timing.write_json(sub, owner)
        if not stop and not reduction:
            seal.seal_unit(None, opened(), key, [task], reader)
        return key

    def decide(key, cause="controller_stop", unseen=True):
        release = opened()
        owner = release.read(release.file("submission", *key))
        evidence = {"job": owner["name"], "replica": owner["replica"], "rjob_uid": owner["uid"],
                    "replica_uid": owner["replica_uid"], "cause": cause, "event": {"resource_name": owner["replica"],
                    "operation": "stop", "result": "succeeded", "timestamp": 1767229800, "receipt": "audit-id",
                    "subject": {"subject_id": "system:serviceaccount:kubebrain:cleanpolicy"}}}
        seal.decide_loss(None, release, key, evidence, unseen, reader)

    def complete():
        for rank in range(case.world):
            run(rank, "strict")
            for unit in ("rep0", "rep1", "rep2"):
                lost = rank == 0 and unit == "rep1"
                if lost:
                    decide(run(rank, unit, stop=True))
                run(rank, unit, int(lost))
            release = opened()
            timing.write_json(release.file("rank", rank), release.rank(rank), exclusive=True)
        release = opened()
        timing.write_json(release.file("matrix"), release.matrix(), exclusive=True)
        return opened()
    return SimpleNamespace(run=run, opened=opened, decide=decide, complete=complete, jobs=jobs, reader=reader, task=task,
                           cloud=cloud, case=case, plan=plan, path=path, timing=timing, launch=launch, seal=seal)


@pytest.mark.parametrize("minutes", [None, -1, 0, 105.01, 105])
def test_elapsed_admission(modules, monkeypatch, minutes):
    case = modules.cases.get_case("dense_te_cp1")
    _, registered = modules.timing.registered_policy(modules.cases.ACTIVE_POLICY)
    values = registered[case.name]
    if minutes is None:
        monkeypatch.delitem(values, "rank1/rep2")
    else:
        monkeypatch.setitem(values, "rank1/rep2", {"upper_elapsed_minutes": minutes, "source": "boundary fixture",
            "components": [{"minutes": minutes, "evidence": "entire allocation"}]})
    if minutes == 105:
        assert modules.timing.unit_contract(case)["rank1/rep2"]["minutes"] == minutes
    else:
        with pytest.raises(ValueError, match="estimate|bound"):
            modules.timing.prepare_matrix(case, "new")


def test_replay_plan_binds_admission_validator_but_not_approval_registry(replay, monkeypatch):
    admission = INTEGRATION / "target_timing_admission.py"
    approval_table = INTEGRATION / "target_timing_resource_approvals.py"
    monkeypatch.setattr(replay.timing, "task_module_sources", lambda _entries: {admission, approval_table})
    plan = replay.timing.prepare_matrix(replay.case, "admission-source-binding")
    assert str(admission) in plan["source_sha256"]
    assert str(approval_table) not in plan["source_sha256"]


@pytest.mark.parametrize("entry_name", (
    "target_dense_timing_matrix.py",
    "target_dense_fake_work.py",
    "target_qwen_fake_work.py",
    "capture_target_native.py",
    "probe_target_capture.py",
    "probe_target_model_constructors.py",
    "prepare_target_dense_overlap_timing_cpu.py",
    "prepare_target_overlap_cpu.py",
    "probe_target_qwen_parallel_replay.py",
    "probe_target_qwen_overlap_replay.py",
    "build_active_compute_trace.py",
    "analyze_nsys_launches.py",
))
def test_actual_entrypoint_closure_contains_path_loaded_capture_dependencies(modules, entry_name):
    sources = modules.timing.task_module_sources([INTEGRATION / entry_name])
    profiler = modules.timing.ROOT / "megatron/profiler"
    if entry_name == "target_dense_timing_matrix.py":
        assert modules.timing.TRACE_PARSER in sources
    elif entry_name in {"build_active_compute_trace.py", "analyze_nsys_launches.py"}:
        # These entrypoints convert or analyze completed traces and do not load
        # the capture runtime. Their closure must not claim capture ownership.
        assert profiler / "core020_capture.py" not in sources
        assert profiler / "cp_primitives.py" not in sources
    else:
        assert profiler / "core020_capture.py" in sources
        assert profiler / "cp_primitives.py" in sources
    if entry_name == "prepare_target_overlap_cpu.py":
        assert INTEGRATION / "capture_target_native.py" in sources


def test_source_collector_fails_closed_for_missing_dynamic_module(modules, monkeypatch):
    monkeypatch.setitem(modules.timing.DYNAMIC_SOURCE_PATHS, "core020_capture.py",
                        ("megatron/profiler/missing_dynamic_capture_dependency.py",))
    with pytest.raises(ValueError, match=r"Missing regular file.*missing_dynamic_capture_dependency"):
        modules.timing.task_module_sources([INTEGRATION / "probe_target_capture.py"])


def test_source_collector_and_drift_ignore_all_approval_registries(modules, tmp_path):
    approval_tables = modules.timing.APPROVAL_REGISTRIES
    source = tmp_path / "runner.py"
    source.write_text("value = 1\n")

    collected = modules.timing.execution_source_paths([*approval_tables, source])
    assert collected == {source.resolve()}
    assert modules.timing.execution_source_hashes({str(path): "0" * 64 for path in approval_tables}) == {}
    for approval_table in approval_tables:
        assert modules.timing.task_module_sources([approval_table]) == set()

    under_target, drift = modules.timing.target_source_drift(
        {str(path): "0" * 64 for path in approval_tables},
        submitted=approval_tables, immutable=approval_tables)
    assert under_target == {}
    assert drift == {"refrozen": [], "unobserved": []}


@pytest.fixture
def source_closure(modules, tmp_path, monkeypatch):
    harness = tmp_path / "runner.py"
    dependency = tmp_path / "dynamic.py"
    target = tmp_path / "target" / "entry.py"
    target.parent.mkdir()
    harness.write_text("value = 1\n")
    dependency.write_text("value = 2\n")
    target.write_text("value = 3\n")
    monkeypatch.setattr(modules.timing, "ROOT", tmp_path)
    monkeypatch.setattr(modules.timing, "TARGET", target.parent)
    reachable = {harness}
    monkeypatch.setattr(modules.timing, "task_module_sources", lambda entries, **kw: reachable)
    pins = {str(path): modules.timing.sha256(path) for path in (harness, target)}
    return SimpleNamespace(timing=modules.timing, harness=harness, dependency=dependency,
                           target=target, reachable=reachable, pins=pins)


def test_execution_source_closure_refuses_empty_manifest(source_closure):
    with pytest.raises(ValueError, match="manifest is empty"):
        source_closure.timing.require_current_execution_source_closure({})


def test_execution_source_closure_refuses_manifest_without_target(source_closure):
    f = source_closure
    with pytest.raises(ValueError, match="target source manifest is empty"):
        f.timing.require_current_execution_source_closure({str(f.harness): f.pins[str(f.harness)]})


@pytest.mark.parametrize("kind", ["target", "immutable"])
def test_execution_source_closure_refuses_immutable_drift_even_with_refreeze(source_closure, kind):
    f = source_closure
    path = f.target if kind == "target" else f.harness
    path.write_text("value = 4\n")
    manifest = {name: f.timing.sha256(name) for name in f.pins}
    with pytest.raises(ValueError, match="target or immutable"):
        f.timing.require_current_execution_source_closure(f.pins, manifest,
            immutable=[f.harness] if kind == "immutable" else [])


def test_execution_source_closure_refuses_unpinned_immutable_source(source_closure):
    f = source_closure
    with pytest.raises(ValueError, match="immutable source manifest is incomplete"):
        f.timing.require_current_execution_source_closure(f.pins, immutable=[f.dependency])


@pytest.mark.parametrize("submitted", ["absent", "paths", "partial", "stale"])
def test_execution_source_closure_refuses_incomplete_harness_refreeze(source_closure, submitted):
    f = source_closure
    f.harness.write_text("value = 4\n")
    candidate = {"absent": (), "paths": list(f.pins),
                 "partial": {str(f.harness): f.timing.sha256(f.harness)}, "stale": f.pins}[submitted]
    with pytest.raises(ValueError, match="complete refreeze|digest is not current"):
        f.timing.require_current_execution_source_closure(f.pins, candidate)


def test_execution_source_closure_accepts_complete_current_refreeze(source_closure):
    f = source_closure
    f.harness.write_text("value = 4\n")
    manifest = {name: f.timing.sha256(name) for name in f.pins}
    target, drift = f.timing.require_current_execution_source_closure(f.pins, manifest)
    assert target == {str(f.target): True}
    assert drift == {"refrozen": [str(f.harness)], "unobserved": []}


@pytest.mark.parametrize("refreeze", [False, True])
def test_execution_source_closure_detects_new_reachable_dependency(source_closure, refreeze):
    f = source_closure
    f.reachable.add(f.dependency)
    candidate = dict(f.pins)
    if refreeze:
        candidate[str(f.dependency)] = f.timing.sha256(f.dependency)
        _, drift = f.timing.require_current_execution_source_closure(f.pins, candidate)
        assert drift == {"refrozen": [str(f.dependency)], "unobserved": []}
    else:
        with pytest.raises(ValueError, match="complete refreeze"):
            f.timing.require_current_execution_source_closure(f.pins, candidate)


def test_execution_source_closure_accepts_unchanged_manifest_without_refreeze(source_closure):
    f = source_closure
    _, drift = f.timing.require_current_execution_source_closure(f.pins)
    assert drift == {"refrozen": [], "unobserved": []}


@pytest.mark.parametrize("fault", ["missing", "rank", "matrix", "runtime", "alias", "audit", "stopped"])
def test_strict_dependency_before_reservation(replay, fault):
    r = replay.opened()
    if fault != "missing":
        replay.run(0, "strict")
        path = r.file("unit", 0, "strict")
        cert = json.loads(path.read_text())
        if fault == "rank":
            cert["rank"] = 1
        elif fault == "matrix":
            cert["matrix_sha256"] = "f" * 64
        elif fault == "runtime":
            cert["placement"]["runtime"]["driver"] = "different"
        elif fault == "alias":
            Path(next(iter(replay.plan["source_aliases"]))).write_text("altered")
        elif fault == "audit":
            Path(json.loads(Path(cert["business"]["path"]).read_text())["commands"][0]["audit"]).write_text("{}")
        else:
            cert["terminal"]["live_phase"] = "Stopped"
        replay.timing.write_json(path, cert)
    with pytest.raises((ValueError, FileNotFoundError)):
        replay.launch.reserve(replay.opened(), (0, "rep0", 0), None, replay.reader, replay.task, [replay.task],
                              lambda *_: pytest.fail("Invalid certificate reached job serialization"))
    assert not r.file("submission", 0, "rep0", 0).exists()


@pytest.mark.parametrize("fault", ["command", "strict", "unknown", "running", "exposed", "second", "stale"])
def test_loss_refusals(replay, fault):
    key = replay.run(0, "strict", stop=True)
    r = replay.opened()
    path = r.file("business", *key)
    work = json.loads(path.read_text())
    job, replicas = replay.jobs[work["name"]]
    if fault == "command":
        work["commands"][0].update(verdict="FAIL", returncode=1)
        replay.timing.write_json(path, work)
    elif fault == "strict":
        target = Path(work["commands"][0]["rank_business"])
        target.parent.mkdir()
        target.write_text('{"passed":false,"comparison":{"exact":false}}')
    elif fault == "running":
        job["status"]["phase"] = "Running"
    elif fault == "second":
        replay.decide(key)
        key = replay.run(0, "strict", 1, stop=True)
    elif fault == "stale":
        replicas[0]["status"]["containerStatuses"][0]["state"] = {"running": {}}
    with pytest.raises((ValueError, KeyError)):
        replay.decide(key, cause="unknown" if fault == "unknown" else "controller_stop", unseen=fault != "exposed")
    assert not r.file("loss", *key).exists()


def test_timed_reduction_failure_after_strict(replay):
    replay.run(0, "strict")
    key = replay.run(0, "rep0", reduction=True)
    r = replay.opened()
    rows = r.read(r.file("business", *key))["commands"]
    assert [row["verdict"] for row in rows] == ["FAIL", "NOT_RUN", "NOT_RUN", "NOT_RUN"]
    with pytest.raises(ValueError):
        replay.seal.seal_unit(None, r, key, [replay.task], replay.reader)
    assert not r.file("unit", *key[:2]).exists()


def allocation_fixture(name, gpu, node=None):
    return {"metadata": {"uid": name, "creationTimestamp": "2026-01-01T00:00:00Z"},
            "status": {"phase": "Running" if node else "Pending"}, "spec": {"taskSpecs": {"default": {"replicas": 1,
                "template": {"spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": gpu}}}]}}}}}}, (
                [{"status": {"nodeName": node}}] if node else [])


def test_sibling_placement_and_pending_job(replay, tmp_path):
    from target_timing_admission import audit_jobs, isolation
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    dirs = [replay.task, sibling]
    cp1, overlap = "exp-1126-020727-516044", "exp-1125-211214-774277"
    node = "gpu-h800-0157"
    for name, directory in ((cp1, replay.task), (overlap, sibling)):
        receipt(directory, "owner.json", name, 1)
        replay.jobs[name] = allocation_fixture(name, 1, node)
    audit = audit_jobs(None, dirs, 8, replay.reader)
    assert audit["aggregate_task_gpu"] == 3 and audit["excluded_nodes"] == [node]
    with pytest.raises(ValueError, match=node):
        isolation(None, {"name": cp1, "gpu_admission": audit}, dirs, replay.reader, node,
                  "2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z")
    receipt(sibling, "pending.json", "four", 4)
    replay.jobs["four"] = allocation_fixture("four", 4)
    with pytest.raises(ValueError, match="unbound"):
        replay.launch.reserve(replay.opened(), (0, "strict", 0), None, replay.reader, replay.task, dirs, lambda *_: None)


def test_concurrent_submitters_cannot_take_same_slot(replay, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    receipt(sibling, "busy.json", "busy", 7)
    replay.jobs["busy"] = allocation_fixture("busy", 7, "occupied")
    gate = Barrier(2)
    def submit(rank):
        gate.wait()
        try:
            _, owner = replay.launch.reserve(replay.opened(), (rank, "strict", 0), None, replay.reader, replay.task,
                                             [sibling, replay.task], serialized_unit)
        except ValueError as error:
            assert "reservation" in str(error)
            return 0
        assert owner["excluded_nodes"] == ["occupied"] and owner["gpu_admission"]["aggregate_task_gpu"] == 8
        return 1
    with ThreadPoolExecutor(2) as callers:
        assert sum(callers.map(submit, (0, 1))) == 1


@pytest.mark.parametrize("fault", ["foreign", "duplicate", "competing", "off", "profile", "trace", "rank", "stopped"])
def test_matrix_release_refuses_before_analysis(replay, fault):
    r = replay.complete()
    unit = r.file("unit", 0, "rep0")
    cert = r.read(unit)
    path = Path(cert["business"]["path"])
    work = r.read(path)
    if fault == "rank":
        r.file("rank", 1).unlink()
    elif fault in ("profile", "trace"):
        target = Path(work["commands"][2 if fault == "profile" else 1][fault])
        target.write_bytes(b"X" * target.stat().st_size)
    elif fault == "competing":
        replay.timing.write_json(r.file("submission", 0, "rep0", 1), cert)
    elif fault == "duplicate":
        path = r.file("rank", 0)
        manifest = r.read(path)
        manifest["units"].append(cert["business"])
        replay.timing.write_json(path, manifest)
    elif fault == "off":
        work["commands"].pop(0)
        replay.timing.write_json(path, work)
        cert["business"]["sha256"] = replay.timing.sha256(path)
        replay.timing.write_json(unit, cert)
    else:
        owner_path = Path(cert["submission"]["path"])
        owner = r.read(owner_path)
        if fault == "foreign":
            owner["matrix_sha256"] = "f" * 64
        else:
            owner["terminal"]["phase"] = "Stopped"
        replay.timing.write_json(owner_path, owner)
        cert["submission"]["sha256"] = replay.timing.sha256(owner_path)
        replay.timing.write_json(unit, cert)
    with pytest.raises((ValueError, FileNotFoundError)):
        replay.opened().resolve("formal", replay.case.native_timing_marker)


@pytest.mark.parametrize("fault", ["model", "memory", "cpu", "gpu", "image", "exclusion", None])
def test_serialized_unit_matches_plan(replay, fault):
    replay.run(0, "strict")
    job, _ = replay.jobs["job-0-strict-0"]
    spec = job["spec"]["taskSpecs"]["default"]
    container, = spec["template"]["spec"]["containers"]
    excluded = []
    if fault == "model":
        spec["positiveTags"] = []
    elif fault in ("memory", "cpu", "gpu"):
        container["resources"]["limits"]["nvidia.com/gpu" if fault == "gpu" else fault] = "0"
    elif fault == "image":
        container["image"] = "tag"
    elif fault == "exclusion":
        excluded = ["gpu-h800-0157"]
    blockers = []
    checks = replay.launch.serialized_checks(spec, replay.plan, excluded, blockers)
    assert checks['serialized_task'] == spec and bool(blockers) is bool(fault)
    if fault == 'model':
        assert not checks['node_exclusion_check']['h800_required'] and any('H800 positive tag' in b for b in blockers)
    if fault == 'exclusion':
        assert not checks['node_exclusion_check']['excluded_nodes_enforced'] and any('excluded task node' in b for b in blockers)
    if fault:
        with pytest.raises(ValueError):
            replay.launch.verify_task(spec, replay.plan, excluded)
    else:
        replay.launch.verify_task(spec, replay.plan, excluded)


@pytest.mark.parametrize("memory,valid", [
    ("128000Mi", True),
    ("125Gi", True),
    ("131072000Ki", True),
    ("134217728000", True),
    ("124Gi", False),
    ("128G", False),
    ("128000M", False),
    ("125GiB", False),
])
def test_verify_task_memory_quantity_canonicalization(replay, memory, valid):
    replay.run(0, "strict")
    job, _ = replay.jobs["job-0-strict-0"]
    spec = copy.deepcopy(job["spec"]["taskSpecs"]["default"])
    spec["template"]["spec"]["containers"][0]["resources"]["limits"]["memory"] = memory
    if valid:
        replay.launch.verify_task(spec, replay.plan, [])
    else:
        with pytest.raises(ValueError, match="Serialized unit allocation differs"):
            replay.launch.verify_task(spec, replay.plan, [])


def test_unnamed_legacy_owner_requires_evidence_that_no_job_was_created(replay):
    from target_timing_admission import inventory
    path = replay.task / "qwen_submission_held.json"
    evidence = replay.task / "ended.json"
    owner = {"gpu": 1, "expected_nfs": "mount", "freeze_released": True, "freeze_release_evidence": str(evidence)}
    replay.timing.write_json(path, owner)
    assert inventory([replay.task])[1]
    row = {"receipt": str(path), "source_freeze_released": True, "jobs": ["unknown"], "owner_exit_code": 1, "hash_mismatches": []}
    replay.timing.write_json(evidence, {"owners": [row]})
    assert inventory([replay.task])[1]
    replay.timing.write_json(evidence, {"owners": [dict(row, jobs=[])]})
    assert not inventory([replay.task])[1]
    replay.timing.write_json(path, dict(owner, reservation=True))
    assert inventory([replay.task])[1]


def test_prospective_policy_leaves_frozen_unit_bounds_intact(replay, monkeypatch):
    import target_timing_cases as registry
    timing = replay.timing
    old = replay.plan
    policy, bounds = copy.deepcopy(timing.registered_policy(registry.ACTIVE_POLICY))
    policy.update(version='future-test', margin_minutes=17)
    monkeypatch.setitem(registry.REPLAY_POLICIES, policy['version'], (policy, bounds))
    monkeypatch.setattr(registry, 'ACTIVE_POLICY', policy['version'])
    with pytest.raises(ValueError, match='cap 103'):
        timing.unit_contract(replay.case)
    timing.validate_matrix(old)
    for rank, unit in product(range(2), ('strict', 'rep0', 'rep1', 'rep2')):
        row = replay.launch.preview(replay.opened(), rank, unit, 0, {})
        assert (row['minutes'], row['limit_minutes'], row['job_created']) == (55 if unit == 'strict' else 104, 105, False)
    forged = copy.deepcopy(old)
    forged['units']['rank0/rep2']['elapsed_bound']['source'] = 'unregistered'
    with pytest.raises(ValueError, match='freeze differs'):
        timing.validate_matrix(forged)
    # Pre-versioned plans resolve only against the historical registry.
    legacy, _ = timing.registered_policy('schema-2')
    old = dict(old, schema_version=2, policy=legacy, units=timing.unit_contract(replay.case, 'schema-2'),
               resources=timing.replay_resources(legacy, include_mounts=False))
    timing.validate_matrix(old)
    with pytest.raises(ValueError, match='freeze differs'):
        timing.validate_matrix(dict(old, policy={**legacy, 'limit_minutes': 116}))


def test_cp2_has_no_timing_bound(modules):
    assert modules.cases.get_case('dense_te_cp2') == modules.cases.CP2_OPERANDS
    for case in ('dense_te_cp2', modules.cases.CP2_OPERANDS):
        with pytest.raises(ValueError, match='no registered per-rank/unit elapsed bound'):
            modules.timing.prepare_matrix(case, 'unbound')


@pytest.fixture
def cp_receipts(modules, monkeypatch):
    from context_operands import protocol, rank_binding, seal
    from probe_target_model_constructors import expected_control
    case = modules.cases.CP2_OPERANDS
    # CPU-only fixture; never add elapsed estimates or create a plan for this case.
    monkeypatch.setitem(modules.cases.CASES, case.name, case)
    rank = 0
    spec = protocol(case)
    native = dict(rank=rank, report='native/rank0.json', report_sha256=seal('native rank0'),
                  steps=[{'reductions': 2} for _ in range(15)])
    manifest = dict(case=case.name, ranks=[dict(rank=rank, audit_sha256=native['report_sha256'], steps=[seal(i) for i in range(15)])])
    q = dict(case=case.name, context_manifest=manifest, reductions=[dict(step=i, members=[0, 1], peer_ordinals=[j, j], op=op, original_inputs_exact=True, completed_outputs_exact=True) for i in range(15) for j, op in enumerate(('SUM', 'MAX'))])
    binding = rank_binding(case, rank, q, 'qualification.json', seal(q), native)
    identity = dict(qualification_sha256=binding['qualification_sha256'], context_manifest_sha256=seal(manifest),
                    pilot_steps=None, context_attention=binding['context_attention'], arguments=modules.cases.training_arguments(case, None),
                    resolved_configuration=expected_control(case), source_sha256=binding['sources'].copy())
    business, audit = strict_reports(modules, 'dense_te_cp1', rank)
    audit['case'] = case.name
    for i, row in enumerate(audit['steps']):
        row.update(iteration=i, returned_loss={}, context_local_sends=[dict(endpoint=ep, raw_sha256='e'*64)
                   for phase in spec.rounds for mb in range(case.microbatches) for ep in spec.expected(rank, i, phase, mb)
                   if ep['comm_func'] == 'isend'])
    business.update(identity, case=case.name, pipeline_receives=60, comparison=modules.fake.compare_work(audit, audit, case))
    def timed(mode):
        row = next(r for r in modules.timing.rank_commands('/fixture', rank, case) if r['mode'] == mode)
        verdict, lines = capture(row)
        verdict.update(identity, case=case.name, context_steps=copy.deepcopy(binding['context_steps']), trace_sha256='f'*64)
        for step in verdict['reductions']:
            first, = step['collectives']
            step['collectives'] = [dict(first, ordinal=i, op=op, members=[0, 1]) for i, op in enumerate(('SUM', 'MAX'))]
        return verdict, row, lines
    return SimpleNamespace(case=case, business=business, audit=audit, binding=binding, timed=timed)


def test_strict_requires_each_producer_field_and_the_reviewers_negative(modules, cp_receipts):
    from target_timing_release import strict_content
    f = cp_receipts
    initial, per_step = modules.fake.comparison_fields(f.case)
    assert len(initial) == 6 and len(per_step) == 18 and 'returned_loss' in per_step
    strict_content(f.case, 0, f.business, f.binding)
    for fields, required in ((f.business['comparison']['initial_fields_equal'], initial),
                             *((s['fields_equal'], per_step) for s in f.business['comparison']['steps'])):
        for name in required:
            del fields[name]
            with pytest.raises(ValueError, match='did not exactly match'):
                strict_content(f.case, 0, f.business, f.binding)
            fields[name] = True
    for key in ('qualification_sha256', 'context_manifest_sha256'):
        del f.business[key]
    for step in f.business['comparison']['steps']:
        del step['fields_equal']['returned_loss']
    with pytest.raises(ValueError):
        strict_content(f.case, 0, f.business, f.binding)


@pytest.mark.parametrize('field', ['qualification_sha256', 'context_manifest_sha256', 'audit', 'pilot_steps', 'timing_mode', 'pipeline_receives'])
def test_strict_rejects_foreign_or_incomplete_identity(cp_receipts, field):
    from target_timing_release import strict_content
    from context_operands import seal
    f = cp_receipts
    if field == 'audit':
        f.business['source_sha256']['native/rank0.json'] = seal('foreign audit')
    elif field.endswith('sha256'):
        # Internally consistent substitute, including its source entry, is still not the selected input.
        other = seal({'case': f.case.name, 'ranks': [0, 1, 2, 3], 'other_release': True})
        f.business[field] = other
        if field == 'qualification_sha256':
            f.business['source_sha256']['qualification.json'] = other
    else:
        f.business[field] = {'pilot_steps': 2, 'timing_mode': 'off', 'pipeline_receives': 59}[field]
    with pytest.raises(ValueError):
        strict_content(f.case, 0, f.business, f.binding)


@pytest.mark.parametrize('fault', ['wrong peer', 'swapped round', 'missing final gradient', 'unused send'])
def test_strict_audit_needs_all_defined_sends(cp_receipts, fault):
    from target_timing_release import strict_verdict
    f = cp_receipts
    window = strict_verdict(f.case, 0, f.business, f.audit, f.binding)
    assert window['local_sends'] == [192] * 15
    rows = f.audit['steps'][14]['context_local_sends']
    assert rows[-1]['endpoint']['role'] == 'dkv'
    if fault == 'wrong peer':
        rows[-1]['endpoint']['destination_rank'] = 3
    elif fault == 'swapped round':
        rows[-2:] = reversed(rows[-2:])
    elif fault == 'missing final gradient':
        rows.pop()
    else:
        rows.append(rows[-1])
    with pytest.raises(ValueError, match='CP rank 0 exchange'):
        strict_verdict(f.case, 0, f.business, f.audit, f.binding)


@pytest.mark.parametrize('mode', ('off', 'on', 'nvtx', 'on_nvtx'))
@pytest.mark.parametrize('fault', ['qualification', 'manifest', 'missing final exchange', 'reduction', 'missing reduction',
                                   'budget_diagnostic', 'attention_replay', 'pilot_steps', 'synthetic_fixture'])
def test_timed_capture_cannot_inherit_live_checks(modules, cp_receipts, mode, fault):
    from target_timing_release import strict_verdict
    f = cp_receipts
    strict_verdict(f.case, 0, f.business, f.audit, f.binding)
    report, row, lines = f.timed(mode)
    assert modules.timing.validate_capture(report, row, lines, binding=f.binding)['context_completion']['context_steps'] == f.binding['context_steps']
    if fault == 'qualification':
        report['qualification_sha256'] = '2' * 64
    elif fault == 'manifest':
        report['context_manifest_sha256'] = '2' * 64
    elif fault == 'missing final exchange':
        report['context_steps'][-1]['endpoints_consumed'] -= 2
    elif fault == 'reduction':
        report['reductions'][-1]['collectives'][0]['output_exact'] = False
    elif fault == 'missing reduction':
        report['reductions'][-1]['collectives'].pop()  # Still nonempty; every remaining exactness flag is true.
    else:
        report[fault] = 2 if fault == 'pilot_steps' else True
    with pytest.raises(ValueError):
        modules.timing.validate_capture(report, row, lines, binding=f.binding)


@pytest.mark.parametrize('mode', ['off', 'on', 'on_nvtx'])
def test_full_cp2_capture_requires_typed_completion_and_exact_pp_commands(modules, cp_receipts, mode):
    timing = modules.timing
    b, row, lines = cp_receipts.timed(mode)
    def validate(report, trace):
        return timing.validate_capture(report, row, trace, binding=cp_receipts.binding)
    assert validate(b, lines)['pp_records'] == (0 if mode == 'off' else 80)
    for field, value in [('members', [False, True]), ('members', [0., 1.]), ('ordinal', False), ('ordinal', 0.),
                         ('step_ordinal', False), ('step_ordinal', 0.), ('endpoints_consumed', True),
                         ('endpoints_consumed', float(b['context_steps'][0]['endpoints_consumed']))]:
        bad = copy.deepcopy(b)
        target = bad['context_steps'][0] if field in ('endpoints_consumed', 'step_ordinal') else bad['reductions'][0]['collectives'][0]
        target['ordinal' if field == 'step_ordinal' else field] = value
        with pytest.raises(ValueError, match='CP step inventory|reduction order'): validate(bad, lines)
    if mode != 'off':
        i = next(i for i, line in enumerate(lines) if ':send_forward(' in line)
        def replace(old, new):
            assert old in lines[i]
            return [*lines[:i], lines[i].replace(old, new), *lines[i+1:]]
        assert validate(b, replace('description=None', "description='ignore,duration=-1.0'"))['pp_records'] == 80
        for old, new in [('stage_id=0', 'stage_id=99,stage_id=0'), ('duration=0.0', 'duration=-1.0,duration=0.0'),
                         ('batch_id=0', 'batch_id=1'), (',cmd_uid=cmd-000000000000', '')]:
            with pytest.raises(ValueError, match='pipeline CMD'): validate(b, replace(old, new))


@pytest.mark.parametrize('mode', ['off', 'on_nvtx'])
def test_formal_command_identities_in_producer_trace(cp_receipts, modules, mode):
    b, row, _ = cp_receipts.timed(mode)
    b['samples'], lines = producer_capture(cp_receipts.case, mode, 5)
    def admit(trace):
        return modules.timing.validate_capture(b, row, trace, binding=cp_receipts.binding)
    assert admit(lines)['pp_records'] == (0 if mode == 'off' else 80)
    if lines:
        for trace in colliding_pp_traces(lines):
            with pytest.raises(ValueError, match='Duplicate command UID'):
                admit(trace)


def test_formal_cmd_off_projection(cp_receipts, modules, tmp_path, monkeypatch):
    import analyze_target_dense_q6 as analysis
    business, _, lines = cp_receipts.timed('off')
    assert not lines
    raw = tmp_path/'trace.txt'; raw.write_bytes(b'')
    path = tmp_path/'business.json'; business['trace_sha256'] = modules.timing.sha256(raw)
    inputs = analysis.Inputs(tmp_path); inputs.context_bindings[0] = cp_receipts.binding
    def read():
        modules.timing.write_json(path, business)
        return analysis.capture_samples(inputs, path, raw, 0, 'off', cp_receipts.case)
    assert not read()[1]
    monkeypatch.setattr(modules.timing, 'validate_capture', lambda *args, **kwargs: None)
    business['samples'][5]['commands'].append(dict(trace='unexpected', name='forward_step', duration_ms=1.))
    with pytest.raises(ValueError, match='exact business sample'):
        read()


@pytest.mark.parametrize('fault', ['duplicate_batch', 'pp_uid', 'duration'])
def test_formal_business_matches_projected_raw_step(cp_receipts, modules, tmp_path, monkeypatch, fault):
    import analyze_target_dense_q6 as analysis
    timing = modules.timing
    case = cp_receipts.case
    business, row, _ = cp_receipts.timed('on_nvtx')
    business['samples'], lines = producer_capture(case, 'on_nvtx', 5)
    first, second, *_ = [c for c in business['samples'][5]['commands'] if c['name'] == 'forward_step']
    old = second['trace']
    second['duration_ms'] += 3.
    second['trace'] = old.replace('duration=' + str(timing.trace_parser()(old)[2]['duration']) + ',',
                                  f"duration={second['duration_ms']},", 1)
    assert second['trace'] != old
    lines[lines.index(old)] = second['trace']
    raw = tmp_path/'trace.txt'; raw.write_text('\n'.join(lines) + '\n')
    business['trace_sha256'] = timing.sha256(raw)
    path = tmp_path/'business.json'
    inputs = analysis.Inputs(tmp_path); inputs.context_bindings[0] = cp_receipts.binding
    def read():
        timing.write_json(path, business)
        return analysis.capture_samples(inputs, path, raw, 0, 'on_nvtx', case)
    assert len(read()[1]) == 10
    assert analysis.event_totals(business['samples'][5], case)['total'] == pytest.approx(19.)
    if fault == 'duplicate_batch':
        second.update(first)
    elif fault == 'pp_uid':
        parse = timing.trace_parser()
        pp_uid = next(parse(line)[2]['cmd_uid'] for line in lines if ':send_forward(' in line)
        second['trace'] = second['trace'].replace(parse(second['trace'])[2]['cmd_uid'], pp_uid)
    else:
        second['duration_ms'] += 1.
    with pytest.raises(ValueError, match='exact business sample'):
        timing.validate_capture(business, row, lines, binding=cp_receipts.binding)
    # Exercise the independent check on the analysis projection even if upstream admission is bypassed.
    monkeypatch.setattr(timing, 'validate_capture', lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match='exact business sample'):
        read()


def test_released_cp2_strict_content_only(modules):
    from context_operands import admit, rank_binding, require_release, seal
    from target_timing_release import strict_content
    case = modules.cases.CP2_OPERANDS
    task = modules.timing.TASK
    files = case.evidence(task)
    q = json.loads(files['qualification'].read_bytes()); native = json.loads(files['native_business'].read_bytes())
    owner = json.loads(files['qualification_submission'].read_bytes())
    qsha = modules.timing.sha256(files['qualification'])
    assert qsha == '64c0fda779718b27a4b7642661a3506734cc0cce41b47b8560131d91002b3469'
    from archived_operands import archived_sources
    with archived_sources(case) as producer_task:
        manifest, _ = admit(case, native, q, modules.timing.sha256(files['native_business']), 'all')
        assert seal(manifest) == '4637b62c10bc31fc5069832a1df3abb45fb84f13bd71771d9239f6977fed7dae'
        assert modules.timing.prerequisites([], case, task)['cpu_replay_readiness']
    require_release(case, owner, qsha, 'all')
    for bad_owner in (dict(owner, qualification_sha256='a'*64), dict(owner, owner_exit_code=1),
                      dict(owner, terminal={'phase': 'Stopped'}), dict(owner, freeze_released=False)):
        with pytest.raises(ValueError, match='not the released CPU wire report'):
            require_release(case, bad_owner, qsha, 'all')
    for rank in range(4):
        business = json.loads((task / f'target_dense_te_cp2_strict_replay_business_20261126_rank{rank}.json').read_bytes())
        binding = rank_binding(case, rank, q, producer_task / files['qualification'].name, qsha, native['ranks'][rank])
        strict_content(case, rank, business, binding)
        assert len(business['comparison']['steps']) == 15 and business['pipeline_receives'] == 60
        assert all(len(s['fields_equal']) == 18 for s in business['comparison']['steps'])
        if rank == 0:
            for field in ('qualification_sha256', 'context_manifest_sha256'):
                del business[field]
            for step in business['comparison']['steps']:
                del step['fields_equal']['returned_loss']
            with pytest.raises(ValueError):
                strict_content(case, rank, business, binding)


def test_final_backward_endpoint_faults_precede_payload_reads(modules, monkeypatch, tmp_path):
    from context_operand_runtime import torch
    from context_replay_completion import ReplayOperands
    from context_operands import protocol
    case = modules.cases.CP2_OPERANDS
    task = modules.timing.TASK
    q = json.loads(case.evidence(task)['qualification'].read_bytes())
    spec = protocol(case)
    rank, ordinal = 0, case.steps - 1
    layout = dict(format='sbhd', k=[2, spec.sequence//2, spec.batch, spec.heads, spec.channels],
                  mask='causal', fp8=False, a2a_size=1, backend='test', deterministic=False, dropout=0.)
    layout['v'] = layout['k']
    # Generate protocol-shaped records. Only the real hash in the released manifest can authorize a read.
    records = [dict(endpoint=ep, layout=layout, raw_sha256='a'*64) for phase in spec.rounds
               for mb in range(case.microbatches) for ep in spec.expected(rank, ordinal, phase, mb)]
    assert len(records) == 384 and records[-2]['endpoint']['role'] == 'dkv'
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: rank)
    monkeypatch.setattr(torch.distributed, 'get_process_group_ranks', lambda _: [0, 1])
    monkeypatch.setattr(torch.distributed, 'get_backend', lambda _: 'fake')
    reference = {'steps': [{} for _ in range(case.steps)]}
    live = ReplayOperands(case, tmp_path, 'timed', manifest=q['context_manifest'], reference=reference, device='cpu')
    live.ordinal = ordinal
    monkeypatch.setattr(live, 'load', lambda _: pytest.fail('invalid inventory reached payload reader'))
    for fault, message in [('wrong peer', 'unexpected endpoint'), ('swapped round', 'unexpected endpoint'),
                           ('missing final gradient', 'missing endpoint'), ('extra operand', 'unexpected endpoint'),
                           ('valid shape but foreign wire hash', 'rank inventory changed')]:
        rows = copy.deepcopy(records)
        if fault == 'wrong peer':
            rows[-2]['endpoint']['destination_rank'] = 3
        elif fault == 'swapped round':
            rows[-4:] = rows[-2:] + rows[-4:-2]
        elif fault == 'missing final gradient':
            del rows[-2:]
        elif fault == 'extra operand':
            rows.append(rows[-1])
        reference['steps'][-1]['context_exchanges'] = rows
        with pytest.raises(ValueError, match='CP rank 0 exchange .*'+message):
            live.begin(object())
    live.native = {'last backward receive': records[-1]}
    live.counts = dict.fromkeys(spec.rounds, case.microbatches)
    with pytest.raises(ValueError, match='last backward receive: unused record'):
        live.end()
    assert live.completed_steps == []


def test_cp_reader_binds_selected_attempts_full_trace_and_rebased_ordinal(cp_receipts, modules, tmp_path):
    import analyze_target_dense_q6 as analysis
    from context_exchanges import PARENT_BASIS
    from tests.unit_tests.profiler.test_target_overlap_simulation import trace_line
    case = cp_receipts.case
    inputs = analysis.Inputs(tmp_path)
    rows, selected = [], {}
    ordinal = 13
    for rank in range(case.world):
        report, _, _ = cp_receipts.timed('on')
        row = next(r for r in modules.timing.rank_commands(tmp_path, rank, case) if r['mode'] == 'on' and r['repetition'] == 2)
        # The real resolver selects attempt 1 after a loss. Its artifact map contains only the selected pair.
        directory = tmp_path / f'rank{rank}' / 'rep2' / 'attempt1' / row['tag'] / 'samples'
        directory.mkdir(parents=True)
        row.update(trace=str(directory / f'rank{rank}.txt'), rank_business=str(directory / 'business.json'))
        inputs.context_bindings[rank] = cp_receipts.binding
        report.update(rank=rank, context_attention=dict(cp_comm_type='p2p', num_query_groups=32, kv_channels=128))
        lines = []
        for s in report['samples'][5:]:
            s['commands'] = []
            step = []
            counts, pp = (row['expected'][k] for k in ('coarse_per_measured_step', 'pp_per_measured_step'))
            for name, width in (counts | pp).items():
                for batch in range(width):
                    fields = dict(stage_id=rank//2, batch_id=(s['ordinal']-5)*width + batch, mg_state='fixture',
                                  duration=1., sub_operations=[], cmd_uid=f'r{rank}-{name}-{s["ordinal"]}-{batch}')
                    if name in ('forward_step', 'backward_step'):
                        fields['timing_basis'] = PARENT_BASIS
                    if name in pp:
                        fields['group_kind'] = 'pp'
                    line = pp_trace(case, rank, name, fields['batch_id']) if name in pp else trace_line(rank, name, **fields)
                    step.append(line)
                    if name not in pp:
                        s['commands'].append(dict(trace=line, name=name, sub_operations=[], duration_ms=1., timing_basis=fields.get('timing_basis')))
            lines.extend(step)
            if s['ordinal'] == ordinal:
                selected[rank] = step
        Path(row['trace']).write_text('\n'.join(lines)+'\n')
        report['trace_sha256'] = analysis.sha256(row['trace'])
        analysis.write_json(row['rank_business'], report)
        inputs.expected.update({row[k]: analysis.sha256(row[k]) for k in ('trace', 'rank_business')})
        rows.append(row)
    budget = {'qualification_sha256': cp_receipts.binding['qualification_sha256']}
    traces, _ = analysis.prepare_sample(selected, tmp_path / 'prepared', case)
    def bind(which=rows):
        return analysis.bind_context_sample(case, inputs, which, selected, traces, 2, ordinal, budget)
    result = bind()
    assert [r['full_trace_sha256'] for r in result['ranks']] == [inputs.expected[r['trace']] for r in rows]
    assert result['memberships'][0]['cp'] == [0, 1] and result['memberships'][2]['cp'] == [2, 3]
    assert all(r['trace_sha256'] != r['prepared_sha256'] for r in result['ranks'])
    for replacement in (dict(rows[0], mode='on_nvtx'), dict(rows[0], repetition=1),
                        dict(rows[0], trace=rows[0]['trace'].replace('attempt1', 'attempt0'))):
        with pytest.raises(ValueError, match='released unprofiled'):
            bind([replacement, *rows[1:]])
    path = traces / 'rank0.txt'
    path.write_text(path.read_text().replace('duration=1.0', 'duration=2.0', 1))
    with pytest.raises(ValueError, match='prepared trace changed'):
        bind()
    Path(rows[0]['trace']).write_text('foreign trace\n')
    with pytest.raises(ValueError, match='producer digest'):
        bind()


@pytest.mark.parametrize('fault', ['missing', 'changed', 'foreign', 'synthetic', 'unqualified', 'active union'])
def test_cp_numerical_price_gate_precedes_sample_access(modules, tmp_path, fault):
    import analyze_target_dense_q6 as analysis
    case = modules.cases.CP2_OPERANDS
    inputs = analysis.Inputs(tmp_path)
    qualification = 'a'*64
    inputs.context_bindings = {rank: {'qualification_sha256': qualification} for rank in range(case.world)}
    price = dict(case=case.name, qualification_sha256=qualification, format='qualified-cp-role-medians-v5',
                 synthetic_fixture=fault == 'synthetic', transferable=fault != 'unqualified')
    if fault == 'foreign':
        price['qualification_sha256'] = 'b'*64
    path = tmp_path / 'prices.json'
    analysis.write_json(path, price)
    binding = dict(path=str(path), sha256='c'*64 if fault == 'changed' else analysis.sha256(path), qualification_sha256=qualification)
    if fault == 'missing':
        binding = None
    with pytest.raises(ValueError, match='budget|Budget'):
        analysis.checked_budget(case, binding, inputs)
    assert not inputs.sources


def test_split_repetition_reaches_matrix_release(modules, monkeypatch, request):
    """Use the existing CPU worker/owner fixture all the way through both release scopes."""
    timing = modules.timing
    case = timing.get_case('dense_te_cp1')
    registry = timing.registered_policy('allocation-v1')[1]
    records = dict(registry[case.name])
    base = 'rank0/rep0'
    del records[base]
    reason = dict(unsplit_upper_elapsed_minutes=108.0, slowest_reader_MBps=2, evidence='split worker fixture',
                  profile_flush_MBps={'nvtx': 1.0, 'on_nvtx': 2.0})
    for i, group in enumerate((timing.MODES[:2], timing.MODES[2:])):
        parts = [dict(component=c, mode=m, minutes=3.0, evidence='measured fixture interval')
                 for m in group for c in timing.BOUND_COMPONENTS]
        records[f'{base}_part{i}'] = dict(case=case.name, upper_elapsed_minutes=sum(p['minutes'] for p in parts),
            source=reason['evidence'], components=parts, members=list(group), split_reason=reason)
    monkeypatch.setitem(registry, case.name, records)
    harness = request.getfixturevalue('replay')  # prepares/validates the matrix against the partition
    for rank in range(case.world):
        harness.run(rank, 'strict')
        for unit in harness.opened().rank_units(rank):
            if unit != 'strict':
                harness.run(rank, unit)
        release = harness.opened()
        timing.write_json(release.file('rank', rank), release.rank(rank), exclusive=True)
    release = harness.opened()
    timing.write_json(release.file('matrix'), release.matrix(), exclusive=True)
    for scope, expected in [('formal', 3), ('admission', 1)]:
        resolved = harness.opened().resolve(scope, case.native_timing_marker)
        assert len(resolved['commands']) == expected * case.world * len(timing.MODES)
        assert len({row['tag'] for row in resolved['commands']}) == len(resolved['commands'])
        assert {'rank0/rep0_part0','rank0/rep0_part1'} <= resolved['placements'].keys()


PHASE_M_CASES = ("dense", "expert_replicas", "tensor_parallel", "dense_overlap", "expert_replicas_overlap")


def operational_allocation(case):
    # Synthetic evidence exercises admission only; it is never a production registration.
    return {f"rank{rank}/{unit}": {
        "case": case.name, "rank": rank, "upper_elapsed_minutes": 12,
        "source": f"CPU fixture: {case.name} rank{rank}/{unit} allocation start through publication",
        "components": [{"minutes": 12, "evidence": "CPU fixture including cold children and profile flush"}],
    } for rank in range(case.world) for unit in ("strict", "rep0", "rep1", "rep2")}


@pytest.mark.parametrize("name", PHASE_M_CASES)
def test_phase_m_operational_unit_contract_covers_all_ranks_without_cp_pilot(modules, monkeypatch, name):
    case = modules.cases.get_case(name)
    records = operational_allocation(case)
    monkeypatch.setitem(modules.timing.registered_policy("allocation-v1")[1], name, records)
    monkeypatch.setitem(sys.modules, "operand_pilot_evidence", None)
    units = modules.timing.unit_contract(case, "allocation-v1")
    assert set(units) == set(records) and len(units) == case.world * 4
    members = []
    for rank in range(case.world):
        strict = f"rank{rank}/strict"
        assert units[strict]["members"] == ["strict"] and units[strict]["dependency"] is None
        for repetition in range(3):
            key = f"rank{rank}/rep{repetition}"
            expected = [f"repetition{repetition}_rank{rank}_{mode}" for mode in modules.timing.MODES]
            assert units[key]["members"] == expected and units[key]["dependency"] == strict
            members.extend(units[key]["members"])
    assert len(set(members)) == case.world * 3 * 4
    for key, unit in units.items():
        assert unit["minutes"] == 12 and unit["attempts"] == [0, 1]
        assert unit["directory"] == key + "/attempt{attempt}"
        assert unit["elapsed_bound"] == records[key]
        assert unit["elapsed_bound"] is not records[key]


@pytest.mark.parametrize("name", PHASE_M_CASES)
def test_phase_m_missing_bounds_refuse_before_prerequisites_or_cp_pilot(modules, monkeypatch, name):
    monkeypatch.setitem(sys.modules, "operand_pilot_evidence", None)
    def unexpected(*args):
        pytest.fail("Unregistered allocation reached source or prerequisite reads")
    monkeypatch.setattr(modules.timing, "source_paths", unexpected)
    monkeypatch.setattr(modules.timing, "_matrix_prerequisites", unexpected)
    with pytest.raises(ValueError, match=rf"{name} rank0/strict: no registered per-rank/unit elapsed bound"):
        modules.timing.prepare_matrix(name, "allocation_missing")


@pytest.mark.parametrize("fault, message", [
    ("missing_unit", "rank3/rep2: no registered"),
    ("extra_unit", "unrecognized allocation bound units"),
    ("foreign_case", "foreign or unbound allocation evidence"),
    ("missing_source", "Missing source"),
    ("pilot_source", "Missing source"),
    ("mismatched_components", "Incomplete elapsed bound evidence"),
    ("negative_component", "Incomplete elapsed bound evidence"),
    ("over_limit", "Out-of-limit elapsed estimate"),
])
def test_phase_m_operational_unit_contract_refuses_incomplete_or_foreign_evidence(modules, monkeypatch, fault, message):
    case = modules.cases.get_case("dense")
    records = operational_allocation(case)
    bound = records["rank0/strict"]
    if fault == "missing_unit":
        del records["rank3/rep2"]
    elif fault == "extra_unit":
        records["rank4/strict"] = copy.deepcopy(bound)
    elif fault == "foreign_case":
        bound["case"] = "dense_overlap"
    elif fault == "missing_source":
        bound["source"] = " "
    elif fault == "pilot_source":
        bound["source"] = {"case": case.name, "recording_marker": "op1128a", "pilot_steps": 2}
    elif fault == "mismatched_components":
        bound["components"][0]["minutes"] = 11
    elif fault == "negative_component":
        bound["components"] += [{"minutes": -1, "evidence": "invalid negative fixture interval"},
                                {"minutes": 1, "evidence": "offsetting fixture interval"}]
    else:
        bound["upper_elapsed_minutes"] = bound["components"][0]["minutes"] = 106
    monkeypatch.setitem(modules.timing.registered_policy("allocation-v1")[1], case.name, records)
    monkeypatch.setitem(sys.modules, "operand_pilot_evidence", None)
    with pytest.raises(ValueError, match=message):
        modules.timing.unit_contract(case, "allocation-v1")


def test_unknown_allocation_route_refuses_even_with_registered_bounds(modules, monkeypatch):
    case = replace(modules.cases.get_case("dense"), name="unregistered_allocation_case")
    monkeypatch.setitem(modules.cases.CASES, case.name, case)
    monkeypatch.setitem(modules.timing.registered_policy("allocation-v1")[1], case.name, operational_allocation(case))
    with pytest.raises(ValueError, match="no registered allocation evidence route"):
        modules.timing.unit_contract(case, "allocation-v1")
    with pytest.raises(ValueError, match="Unknown replay policy version"):
        modules.timing.unit_contract(case, "unknown-policy")


@pytest.mark.parametrize("name", ["dense_overlap", "expert_replicas_overlap"])
def test_overlap_allocation_does_not_qualify_missing_residual_evidence(modules, monkeypatch, name):
    from target_dense_residuals import explain_case
    case = modules.cases.get_case(name)
    assert case.residual_policies == {"native": None, "fake": None}
    monkeypatch.setitem(modules.timing.registered_policy("allocation-v1")[1], name, operational_allocation(case))
    assert len(modules.timing.unit_contract(case, "allocation-v1")) == case.world * 4
    for kind in ("native", "fake"):
        result = explain_case({"unknown_activities": [], "activities": []}, 0, case, kind)
        assert result["qualified"] is False and result["policy_applied"] is False
        assert result["evidence"] == "No accepted case-specific residual policy."
