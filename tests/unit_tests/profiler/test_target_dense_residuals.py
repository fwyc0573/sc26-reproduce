"""Source/provenance and exact-count regressions for explained Dense residuals."""

import copy
import hashlib
import importlib
from pathlib import Path
import sqlite3

import pytest


INTEGRATION = Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    return importlib.import_module("target_dense_residuals"), importlib.import_module("analyze_old_dense_native_controls")


def native_step(rank):
    label = f"dense_native_sample|rank={rank}|sample=5"
    step = {"label": label, "start_ns": 0, "end_ns": 1000, "global_tid": 100,
            "phase_ranges": [], "unknown_activities": [], "unknown_kernels": [],
            "activities": [], "qualified": False, "host_ms": 0.001,
            "compute": {"active_ms": 0}, "communication": {"active_ms": 0}}
    phases = [("forward_step", index, 50 + 100 * index, 80 + 100 * index, f"forward{index}")
              for index in range(4)] + [("optimizer_step", 0, 700, 800, "optimizer")]
    for op, batch, start, end, uid in phases:
        fields = {"rank": str(rank), "op": op, "state": "steady" if op == "forward_step" else "finalize",
                  "stage": str(rank // 2), "batch": str(batch), "iter": "5", "cmd_uid": uid, "phase": "compute"}
        step["phase_ranges"].append({"start": start, "end": end, "tid": step["global_tid"],
            "text": "cmd_trace|" + "|".join(f"{key}={value}" for key, value in fields.items()),
            "fields": fields})

    def activity(kind, launch, names):
        row = {"activity": kind, "activity_id": len(step["unknown_activities"]) + 1,
               "kind": None, "op": None, "cmd_uid": None, "launch_ns": launch, "launch_tid": 100,
               "start_ns": 10000 + launch, "end_ns": 10010 + launch,
               "kernel_name": "deliberately misleading nccl kernel",
               "enclosing_nvtx": [{"start": launch - 1, "end": launch + 1, "tid": 100, "text": name + ", op_id = 99"} for name in names]
                    + [{"start": 0, "end": 1000, "tid": 100, "text": label}]}
        step["unknown_activities"].append(row)
        step["activities"].append(row)
        if kind == "kernel":
            step["unknown_kernels"].append(row)

    activity("kernel", 10, ["aten::zeros", "aten::zero_", "aten::fill_"])
    for index in range(4):
        activity("kernel", 90 + 100 * index, ["aten::add_"])
    if rank >= 2:
        for launch, name in ((940, "aten::cat"), (950, "aten::sum"), (960, "aten::div")):
            activity("kernel", launch, [name])
    pattern = [(500, False), (510, True), (520, False), (530, True), (810, True),
               (820, False), (830, True), (840, True), (850, False), (860, True), (870, True)]
    for launch, read in pattern:
        activity("memcpy", launch, ["aten::item", "aten::_local_scalar_dense"] if read
                 else ["aten::to", "aten::_to_copy", "aten::copy_"])
    return step


@pytest.mark.parametrize("rank", range(4))
def test_exact_source_groups_qualify_without_kernel_names(modules, rank):
    residuals, _ = modules
    result = residuals.explain_native(native_step(rank), rank)
    assert result["qualified"]
    assert result["out_of_cmd_count"] == (16 if rank < 2 else 19)
    assert result["unexplained_activity_count"] == 0
    assert all(row["exact_counts"] for row in result["groups"])
    assert sum(row["gpu_activity_ms"] for row in result["groups"]) > 0


@pytest.mark.parametrize("rank", range(4))
def test_native_step_rejects_same_stage_rank_substitution(modules, rank):
    residuals, _ = modules
    with pytest.raises(ValueError, match="step coordinate mismatch"):
        residuals.explain_native(native_step(rank), rank ^ 1)


@pytest.mark.parametrize("field", ("rank", "iter", "stage"))
@pytest.mark.parametrize("mutation", ("missing", "wrong", "none", "stored_only"))
def test_native_cmd_phase_requires_parsed_coordinates(modules, field, mutation):
    residuals, _ = modules
    step = native_step(0)
    phase = step["phase_ranges"][0]
    if mutation == "missing":
        phase["fields"].pop(field)
    else:
        phase["fields"][field] = "None" if mutation == "none" else str(int(phase["fields"][field]) + 1)
    if mutation != "stored_only":
        phase["text"] = "cmd_trace|" + "|".join(f"{key}={value}" for key, value in phase["fields"].items())
    with pytest.raises(ValueError, match="CMD phase coordinate mismatch") as failure:
        residuals.explain_native(step, 0)
    context = failure.value.phase_context
    assert context["index"] == 0 and context["scope"] == phase
    assert context["expected_fields"] == {"rank": "0", "stage": "0", "iter": "5"}
    assert context["parsed_fields"] == residuals.breakdown.parse_cmd_nvtx_label(phase["text"], "cmd_trace")


@pytest.mark.parametrize("field,value", (("rank", 1), ("ordinal", 6),
    ("label", "dense_native_sample|rank=1|sample=5"),
    ("label", "dense_native_sample|rank=0|sample=6"),
    ("label", "dense_native_sample|sample=5")))
def test_native_step_coordinate_fields_must_agree(modules, field, value):
    residuals, _ = modules
    step = native_step(0)
    step[field] = value
    with pytest.raises(ValueError, match="Native Dense residual"):
        residuals.explain_native(step, 0)


@pytest.mark.parametrize("rank", (0, 2))
def test_native_synthetic_phases_do_not_require_cmd_coordinates(modules, rank):
    residuals, native = modules
    step = native_step(rank)
    expected = residuals.explain_native(step, rank)
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE NVTX_EVENTS(start,end,globalTid,text)")
        connection.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,globalTid,correlationId)")
        connection.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)", [
            (0, 1000, 100, step["label"]), (10, 990, 100, f"{rank}_finalize_model_grads_func"),
            (20, 980, 100, "c10d::allreduce_"), (30, 970, 100, "scaling_replay_io|operation=read")])
        synthetic = native.analyze(connection, "dense_native_sample")["steps"][0]["phase_ranges"]
    assert len(synthetic) == 3
    assert all(not scope["text"].startswith("cmd_trace|") for scope in synthetic)
    assert all(not {"rank", "stage", "iter"}.intersection(scope["fields"]) for scope in synthetic)
    step["phase_ranges"] = synthetic + step["phase_ranges"]
    result = residuals.explain_native(step, rank)
    assert result["qualified"] and result["unexplained_activity_count"] == 0
    assert [(group["group"], group["counts"]) for group in result["groups"]] == [
        (group["group"], group["counts"]) for group in expected["groups"]]
    assert step["phase_ranges"][:3] == synthetic


@pytest.mark.parametrize("mutation", ["missing", "extra", "wrong_source", "wrong_thread", "wrong_scope_thread", "wrong_position", "wrong_group", "nested_autograd", "nested_cmd", "no_provenance"])
def test_missing_extra_and_wrongly_placed_work_fails(modules, mutation):
    residuals, _ = modules
    step = native_step(2)
    selected = step["unknown_activities"][1]
    if mutation == "missing":
        step["unknown_activities"].remove(selected)
    elif mutation == "extra":
        added = copy.deepcopy(selected)
        added["activity_id"] = 200
        step["unknown_activities"].append(added)
    elif mutation == "wrong_source":
        selected["enclosing_nvtx"][0]["text"] = "aten::mul"
    elif mutation == "wrong_thread":
        selected["launch_tid"] = 101
    elif mutation == "wrong_scope_thread":
        selected["enclosing_nvtx"][0]["tid"] = 101
    elif mutation == "wrong_position":
        selected["launch_ns"] = 60
        selected["enclosing_nvtx"][0].update(start=59, end=61)
    elif mutation == "wrong_group":
        selected["enclosing_nvtx"][0]["text"] = "aten::cat"
    elif mutation in ("nested_autograd", "nested_cmd"):
        added = dict(selected["enclosing_nvtx"][0])
        added["text"] = "autograd::engine::evaluate_function: MulBackward0" if mutation == "nested_autograd" else "cmd_trace|op=backward_step"
        selected["enclosing_nvtx"].append(added)
    else:
        selected.pop("enclosing_nvtx")
    assert not residuals.explain_native(step, 2)["qualified"]


def test_scalar_signature_or_order_is_not_a_count_only_allowance(modules):
    residuals, _ = modules
    step = native_step(0)
    rows = [row for row in step["unknown_activities"] if row["activity"] == "memcpy"]
    rows[0]["enclosing_nvtx"], rows[1]["enclosing_nvtx"] = rows[1]["enclosing_nvtx"], rows[0]["enclosing_nvtx"]
    assert not residuals.explain_native(step, 0)["qualified"]


def test_residual_gpu_time_never_enters_phases_or_total(modules):
    _, native = modules
    step = native_step(0)
    before = copy.deepcopy(step["compute"])
    summary = native.summarize_steps({"steps": [step], "orphan_correlations": []}, 5, 1, 1, residual_kind="native")
    sample = summary["ranks"][0]["samples"][0]
    assert sample["qualified"]
    assert sample["compute"] == before
    assert all(row["active_ms"] == 0 for row in sample["phases"].values())
    assert sum(group["active_ms"] for group in sample["residual"]["groups"]) > 0


def test_native_allowance_is_not_automatically_applied_to_fake(modules):
    residuals, _ = modules
    assert not residuals.explain_fake(native_step(0), 0)["qualified"]
    empty = native_step(0)
    empty["unknown_activities"] = []
    assert residuals.explain_fake(empty, 0)["qualified"]


def test_independently_bound_fake_policy_requires_exact_counts(modules, tmp_path):
    residuals, _ = modules
    source = tmp_path / "fake_source.py"
    source.write_text("source identified by the fake capture investigation")
    policy = {"capture_kind": "fake", "evidence": "separate fake launch-thread/source investigation",
        "source_sha256": {str(source): hashlib.sha256(source.read_bytes()).hexdigest()},
        "groups": [{"group": "fake_scalar_init", "source": "fake_source.py:1",
            "counts_by_rank": {str(rank): {"kernel": 1} for rank in range(4)},
            "selector": {"activity": "kernel", "required_ranges": ["aten::zeros", "aten::zero_", "aten::fill_"], "position": "before_forward"}}]}
    step = native_step(0)
    step["unknown_activities"] = step["unknown_activities"][:1]
    assert residuals.explain_fake(step, 0, policy)["qualified"]
    step["unknown_activities"] = []
    assert not residuals.explain_fake(step, 0, policy)["qualified"]
    source.write_text("changed source")
    with pytest.raises(ValueError, match="source changed"):
        residuals.explain_fake(step, 0, policy)


def test_orphan_still_disqualifies_explained_residuals(modules):
    _, native = modules
    summary = native.summarize_steps({"steps": [native_step(0)], "orphan_correlations": [123]}, 5, 1, 1, residual_kind="native")
    assert not summary["ranks"][0]["samples"][0]["qualified"]


def test_sqlite_provenance_is_on_launch_thread_and_not_gpu_execution_window(modules):
    _, native = modules
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE TABLE NVTX_EVENTS(start,end,globalTid,text)")
        connection.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,globalTid,correlationId)")
        connection.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,streamId,globalPid,correlationId)")
        thread = 16777216
        connection.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?)", [
            (0, 100, thread, "dense_native_sample|rank=0|sample=5"),
            (10, 20, thread, "aten::add_, op_id = 3"), (10, 20, thread + 1, "aten::mul")])
        connection.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (15,?,1)", (thread,))
        connection.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (200,210,7,?,1)", (thread,))
        step = native.analyze(connection, "dense_native_sample")["steps"][0]
    activity = step["unknown_activities"][0]
    assert activity["start_ns"] > step["end_ns"]
    assert {scope["text"] for scope in activity["enclosing_nvtx"]} == {"dense_native_sample|rank=0|sample=5", "aten::add_, op_id = 3"}


@pytest.mark.parametrize("rank", range(4))
def test_dense_fake_policy_qualifies_all_nine_provenance_groups_per_stage(modules, rank):
    import json

    residuals, _ = modules
    policy_path = (
        Path(__file__).resolve().parents[3]
        / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
        / "target_dense_fake_residual_policy_20261120.json"
    )
    policy = json.loads(policy_path.read_text())
    step = native_step(rank)
    direct = residuals.explain_fake(step, rank, policy)
    by_case = residuals.explain_case(step, rank, "dense", "fake", policy)
    assert direct["qualified"] and by_case["qualified"]
    assert direct["unexplained_activity_count"] == 0
    assert len(direct["groups"]) == 9
    assert all(row["exact_counts"] for row in direct["groups"])
    missing = copy.deepcopy(step)
    missing["unknown_activities"].pop()
    assert not residuals.explain_fake(missing, rank, policy)["qualified"]
    extra = copy.deepcopy(step)
    extra_row = copy.deepcopy(extra["unknown_activities"][0])
    extra_row["activity_id"] = 999
    extra["unknown_activities"].append(extra_row)
    assert not residuals.explain_fake(extra, rank, policy)["qualified"]


def test_exact_ranges_disambiguates_subset_provenance_and_supports_path_policy(modules, tmp_path):
    residuals, _ = modules
    source = tmp_path / "source.py"
    source.write_text("evidence")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    policy_path = tmp_path / "qwen_policy.json"
    policy = {
        "case": "expert_replicas",
        "capture_kind": "native",
        "evidence": "inspect subset vs superset ATen ranges",
        "source_sha256": {str(source): digest},
        "groups": [
            {
                "group": "subset_group",
                "source": "source.py:1",
                "counts_by_rank": {str(r): {"kernel": 1 if r == 0 else 0} for r in range(8)},
                "selector": {
                    "position": "before_optimizer",
                    "activity": "kernel",
                    "required_ranges": ["aten::empty", "aten::fill_"],
                    "exact_ranges": True,
                },
            },
            {
                "group": "superset_group",
                "source": "source.py:2",
                "counts_by_rank": {str(r): {"kernel": 1 if r == 0 else 0} for r in range(8)},
                "selector": {
                    "position": "before_optimizer",
                    "activity": "kernel",
                    "required_ranges": ["aten::empty", "aten::fill_", "aten::ones"],
                    "exact_ranges": True,
                },
            },
        ],
    }
    policy_path.write_text(__import__("json").dumps(policy))
    step = {
        "label": "dense_native_sample|rank=0|sample=5",
        "start_ns": 0,
        "end_ns": 1000,
        "global_tid": 100,
        "phase_ranges": [
            {"start": 50, "end": 100, "fields": {"phase": "compute", "op": "forward_step", "cmd_uid": "f0"}},
            {"start": 700, "end": 800, "fields": {"phase": "compute", "op": "optimizer_step"}},
        ],
        "activities": [],
        "unknown_activities": [
            {
                "activity": "kernel",
                "activity_id": 1,
                "kind": None,
                "op": None,
                "cmd_uid": None,
                "launch_ns": 200,
                "launch_tid": 100,
                "start_ns": 1000,
                "end_ns": 1010,
                "enclosing_nvtx": [
                    {"start": 0, "end": 1000, "tid": 100, "text": "dense_native_sample|rank=0|sample=5"},
                    {"start": 190, "end": 210, "tid": 100, "text": "aten::empty"},
                    {"start": 195, "end": 205, "tid": 100, "text": "aten::fill_, op_id = 1"},
                ],
            },
            {
                "activity": "kernel",
                "activity_id": 2,
                "kind": None,
                "op": None,
                "cmd_uid": None,
                "launch_ns": 300,
                "launch_tid": 100,
                "start_ns": 1020,
                "end_ns": 1030,
                "enclosing_nvtx": [
                    {"start": 0, "end": 1000, "tid": 100, "text": "dense_native_sample|rank=0|sample=5"},
                    {"start": 285, "end": 315, "tid": 100, "text": "aten::ones"},
                    {"start": 290, "end": 310, "tid": 100, "text": "aten::empty"},
                    {"start": 295, "end": 305, "tid": 100, "text": "aten::fill_"},
                ],
            },
        ],
    }
    res = residuals.explain_case(step, 0, "expert_replicas", "native", policy_path)
    assert res["qualified"] is True
    assert res["unexplained_activity_count"] == 0
    assert {g["group"]: g["count"] for g in res["groups"]} == {"subset_group": 1, "superset_group": 1}



def qwen_fake_step(rank):
    """Build one synthetic step matching Qwen3 MoE's 18-group out-of-CMD provenance."""
    label = f"dense_native_sample|rank={rank}|sample=5"
    step = {
        "label": label,
        "start_ns": 0,
        "end_ns": 20000,
        "global_tid": 100,
        "phase_ranges": [
            {
                "start": 100 + 100 * index,
                "end": 150 + 100 * index,
                "fields": {"phase": "compute", "op": "forward_step", "cmd_uid": f"f{index}"},
            }
            for index in range(8)
        ]
        + [{"start": 7000, "end": 8000, "fields": {"phase": "compute", "op": "optimizer_step"}}],
        "activities": [],
        "unknown_activities": [],
    }

    specs = [
        (1, "kernel", ["aten::empty", "aten::fill_", "aten::zeros"], 10),
        (1, "kernel", ["aten::fill_", "aten::zero_", "aten::zeros"], 20),
        (8, "kernel", ["aten::add_"], 1000),
        (8, "kernel", ["aten::empty", "aten::fill_"], 1100),
        (2, "kernel", ["aten::_to_copy", "aten::empty_strided", "aten::fill_", "aten::to"], 1200),
        (2, "memcpy", ["aten::_to_copy", "aten::copy_", "aten::to"], 1300),
        (2, "memcpy", ["aten::_local_scalar_dense", "aten::item"], 1400),
        (2, "kernel", ["aten::_to_copy", "aten::empty_strided", "aten::fill_", "aten::to"], 8100),
        (2, "memcpy", ["aten::_to_copy", "aten::copy_", "aten::to"], 8200),
        (3, "memcpy", ["aten::_local_scalar_dense", "aten::item"], 8300),
    ]
    if rank < 4:
        specs.extend(
            [
                (8, "kernel", ["aten::empty", "aten::fill_", "aten::ones"], 2000),
                (8, "kernel", ["aten::fill_", "aten::ones"], 2100),
                (16, "kernel", ["aten::mul"], 2200),
                (8, "kernel", ["aten::div"], 2400),
                (8, "memcpy", ["aten::copy_"], 2500),
            ]
        )
    else:
        specs.extend(
            [
                (1, "kernel", ["aten::cat", "aten::vstack"], 9000),
                (1, "kernel", ["aten::sum"], 9100),
                (1, "kernel", ["aten::div"], 9200),
            ]
        )

    for count, kind, ranges, base in specs:
        for offset in range(count):
            launch = base + offset * 2
            step["unknown_activities"].append(
                {
                    "activity": kind,
                    "activity_id": len(step["unknown_activities"]) + 1,
                    "kind": None,
                    "op": None,
                    "cmd_uid": None,
                    "launch_ns": launch,
                    "launch_tid": 100,
                    "start_ns": 30000 + launch,
                    "end_ns": 30010 + launch,
                    "enclosing_nvtx": [{"start": 0, "end": 20000, "tid": 100, "text": label}]
                    + [{"start": launch - 1, "end": launch + 1, "tid": 100, "text": text} for text in ranges],
                }
            )
    return step


@pytest.mark.parametrize("case", ("expert_replicas", "tensor_parallel"))
@pytest.mark.parametrize("rank", range(8))
def test_qwen_fake_policies_qualify_all_eighteen_provenance_groups_per_stage(modules, case, rank):
    residuals, _ = modules
    other_case = "tensor_parallel" if case == "expert_replicas" else "expert_replicas"
    policy_path = (
        Path(__file__).resolve().parents[3]
        / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
        / f"target_qwen_{case}_fake_residual_policy_20261120.json"
    )
    step = qwen_fake_step(rank)
    report = residuals.explain_case(step, rank, case, "fake", policy_path)
    assert report["qualified"] is True
    assert report["unexplained_activity_count"] == 0
    assert report["out_of_cmd_count"] == (79 if rank < 4 else 34)
    assert len(report["groups"]) == 18
    assert all(group["exact_counts"] for group in report["groups"])

    missing = copy.deepcopy(step)
    missing["unknown_activities"].pop()
    assert not residuals.explain_case(missing, rank, case, "fake", policy_path)["qualified"]

    extra = copy.deepcopy(step)
    extra_row = copy.deepcopy(extra["unknown_activities"][0])
    extra_row["activity_id"] = 999
    extra["unknown_activities"].append(extra_row)
    assert not residuals.explain_case(extra, rank, case, "fake", policy_path)["qualified"]

    with pytest.raises(ValueError, match="bound to this case"):
        residuals.explain_case(step, rank, other_case, "fake", policy_path)


@pytest.mark.parametrize("case", ("dense", "dense_overlap"))
def test_explicit_native_policy_reaches_dense_summarizer_and_rejects_foreign_case(modules, tmp_path, case):
    _, native = modules
    source = tmp_path / "native_source.py"
    source.write_text("independent synthetic provenance fixture")
    policy = {"case": case, "capture_kind": "native", "evidence": "synthetic fixture only",
        "source_sha256": {str(source): hashlib.sha256(source.read_bytes()).hexdigest()},
        "groups": [{"group": "initialization", "source": "native_source.py:1",
            "counts_by_rank": {"0": {"kernel": 1}},
            "selector": {"activity": "kernel", "required_ranges": ["aten::zeros", "aten::zero_", "aten::fill_"],
                         "position": "before_forward"}}]}
    step = native_step(0)
    step["unknown_activities"] = step["unknown_activities"][:1]
    summary = native.summarize_steps({"steps": [step], "orphan_correlations": []}, 5, 1, 1,
                                     residual_kind="native", residual_policy=policy, case=case)
    sample = summary["ranks"][0]["samples"][0]
    assert sample["qualified"] and sample["residual"]["case"] == case
    assert len(sample["residual"]["groups"]) == 1
    policy["case"] = "expert_replicas"
    with pytest.raises(ValueError, match="bound to this case"):
        native.summarize_steps({"steps": [step], "orphan_correlations": []}, 5, 1, 1,
                               residual_kind="native", residual_policy=policy, case=case)
