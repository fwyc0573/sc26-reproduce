"""Fail-closed, launch-provenance residual accounting for target Dense captures."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from analyze_nsys_launches import summarize


NATIVE_SOURCES = {
    "token_initialization": "megatron/core/pipeline_parallel/schedules.py:2357",
    "token_accumulation": "megatron/core/pipeline_parallel/schedules.py:2397,2444",
    "loss_reporting": "megatron/training/training.py:3601,3603",
    "rerun_decision": "megatron/core/rerun_state_machine.py:268,270",
    "samples_seen": "megatron/training/training.py:3287,3294",
    "observer_norm": "megatron/profiler/core020_capture.py optimizer wrapper (one float conversion)",
    "update_success": "megatron/training/utils/common_utils.py:402,404",
    "norm_statistic": "megatron/training/utils/common_utils.py:379,381,385",
}
NATIVE_EVIDENCE = "test_report_2026-11-19_target_native_attribution.md#Residual activity explanation"


def provenance_names(activity, step):
    names = []
    for scope in activity.get("enclosing_nvtx", []):
        if not isinstance(scope, dict):
            return set()
        if (scope.get("tid") != activity.get("launch_tid")
                or not scope["start"] <= activity["launch_ns"] < scope["end"]):
            return set()
        names.append(re.split(r",\s*(?:seq|op_id)\s*=", scope["text"], maxsplit=1)[0])
    if (activity.get("op") is not None or activity.get("cmd_uid") is not None
            or activity.get("kind") is not None
            or activity.get("launch_tid") != step.get("global_tid")
            or not step.get("start_ns", 0) <= activity["launch_ns"] < step.get("end_ns", 0)
            or step["label"] not in names
            or any(name.startswith(("cmd_trace|", "scaling_replay_io|", "autograd::")) for name in names)):
        return set()
    return set(names)


def phase_boundaries(step):
    forwards = {}
    optimizers = []
    for scope in step["phase_ranges"]:
        fields = scope["fields"]
        if fields.get("phase") != "compute":
            continue
        if fields.get("op") == "forward_step":
            uid = fields.get("cmd_uid", scope["start"])
            previous = forwards.get(uid, (scope["start"], scope["end"]))
            forwards[uid] = (min(previous[0], scope["start"]), max(previous[1], scope["end"]))
        if fields.get("op") == "optimizer_step":
            optimizers.append((scope["start"], scope["end"]))
    return sorted(forwards.values()), max(optimizers, key=lambda pair: pair[1]) if optimizers else None


def residual_report(step, expected, assigned, sources, evidence):
    unknown = step["unknown_activities"]
    unexplained = [row for row in unknown if (row["activity"], row["activity_id"]) not in assigned]
    groups = []
    candidates = defaultdict(list)
    for activity in unexplained:
        names = sorted({scope["text"].split(",", 1)[0] for scope in activity.get("enclosing_nvtx", [])
                        if isinstance(scope, dict) and not scope["text"].startswith("dense_native_sample|")})
        candidates[activity["activity"], tuple(names)].append(activity)
    for name, counts in expected.items():
        activities = [row for row in unknown if assigned.get((row["activity"], row["activity_id"])) == name]
        observed = dict(Counter(row["activity"] for row in activities))
        exact = Counter(observed) == Counter(counts)
        groups.append({"group": name, "source": sources[name], "expected_counts": counts,
                       "counts": observed, "count": len(activities), "exact_counts": exact,
                       **summarize(activities), "activities": activities})
    return {"evidence": evidence, "groups": groups,
            "out_of_cmd_count": len(unknown), "unexplained_activity_count": len(unexplained),
            "out_of_cmd_gpu": summarize(unknown), "unexplained_gpu": summarize(unexplained),
            "scoped_plus_explained_residual_gpu": summarize(
                [row for row in step["activities"] if row["kind"] == "compute"]
                + [row for row in unknown if (row["activity"], row["activity_id"]) in assigned]),
            "unexplained_by_provenance": [{"activity": kind, "enclosing_ranges": list(names),
                "count": len(rows), **summarize(rows), "source_identified": False}
                for (kind, names), rows in sorted(candidates.items())],
            "unexplained_activities": unexplained,
            "qualified": not unexplained and all(group["exact_counts"] for group in groups),
            "phase_accounting": "Residual activities are excluded from every phase and compute total."}


def explain_native(step, rank):
    if rank not in range(4):
        raise ValueError("Native Dense residual policy requires ranks 0..3")
    expected = {"token_initialization": {"kernel": 1}, "token_accumulation": {"kernel": 4},
                "loss_reporting": {"kernel": 3 if rank >= 2 else 0},
                "rerun_decision": {"memcpy": 2}, "samples_seen": {"memcpy": 2},
                "observer_norm": {"memcpy": 1}, "update_success": {"memcpy": 2},
                "norm_statistic": {"memcpy": 4}}
    forwards, optimizer = phase_boundaries(step)
    assigned = {}
    scalar_rows = []
    adds = defaultdict(list)
    reporting = defaultdict(list)
    for activity in step["unknown_activities"]:
        names = provenance_names(activity, step)
        if not names or len(forwards) != 4 or optimizer is None:
            continue
        launch = activity["launch_ns"]
        identity = (activity["activity"], activity["activity_id"])
        if activity["activity"] == "kernel":
            if {"aten::zeros", "aten::zero_", "aten::fill_"} <= names and launch < forwards[0][0]:
                assigned[identity] = "token_initialization"
            elif "aten::add_" in names:
                for index, (_, end) in enumerate(forwards):
                    next_start = forwards[index + 1][0] if index < 3 else optimizer[0]
                    if end <= launch < next_start:
                        adds[index].append(activity)
            elif rank >= 2 and launch >= optimizer[1]:
                operations = names & {"aten::cat", "aten::sum", "aten::div"}
                if len(operations) == 1:
                    reporting[next(iter(operations))].append(activity)
        elif activity["activity"] == "memcpy":
            signature = None
            if {"aten::to", "aten::_to_copy", "aten::copy_"} <= names:
                signature = "construct"
            elif {"aten::item", "aten::_local_scalar_dense"} <= names:
                signature = "read"
            if signature:
                scalar_rows.append((launch, signature, activity))
    if set(adds) == set(range(4)) and all(len(rows) == 1 for rows in adds.values()):
        for rows in adds.values():
            activity = rows[0]
            assigned[activity["activity"], activity["activity_id"]] = "token_accumulation"
    if (rank >= 2 and set(reporting) == {"aten::cat", "aten::sum", "aten::div"}
            and all(len(rows) == 1 for rows in reporting.values())
            and reporting["aten::cat"][0]["launch_ns"] < reporting["aten::sum"][0]["launch_ns"]
            < reporting["aten::div"][0]["launch_ns"]):
        for rows in reporting.values():
            activity = rows[0]
            assigned[activity["activity"], activity["activity_id"]] = "loss_reporting"
    pattern = [("construct", "rerun_decision"), ("read", "rerun_decision"),
               ("construct", "samples_seen"), ("read", "samples_seen"),
               ("read", "observer_norm"), ("construct", "update_success"),
               ("read", "update_success"), ("read", "norm_statistic"),
               ("construct", "norm_statistic"), ("read", "norm_statistic"),
               ("read", "norm_statistic")]
    ordered = sorted(scalar_rows, key=lambda row: row[0])
    if optimizer and len(ordered) == len(pattern):
        for index, ((launch, signature, activity), (wanted, group)) in enumerate(zip(ordered, pattern)):
            correctly_placed = launch < optimizer[0] if index < 4 else launch >= optimizer[1]
            if signature == wanted and correctly_placed:
                assigned[activity["activity"], activity["activity_id"]] = group
    return residual_report(step, expected, assigned, NATIVE_SOURCES, NATIVE_EVIDENCE)


def explain_fake(step, rank, policy=None, capture_kind="fake"):
    if policy is None:
        return residual_report(step, {}, {}, {},
            "No fake residual allowance: source/provenance evidence must be provided separately.")
    if (policy.get("capture_kind") != capture_kind or not policy.get("evidence")
            or not policy.get("source_sha256") or not policy.get("groups")):
        raise ValueError("Fake policy needs independent evidence, bound sources and explicit groups")
    for filename, wanted in policy["source_sha256"].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != wanted:
            raise ValueError("Fake residual policy source changed: " + filename)
    expected, sources, assigned = {}, {}, {}
    forwards, optimizer = phase_boundaries(step)
    for group in policy["groups"]:
        if group["group"] in expected:
            raise ValueError("Fake policy group names must be unique")
        if str(rank) not in group["counts_by_rank"] or not group.get("source"):
            raise ValueError("Fake policy must identify source and exact counts for each rank")
        expected[group["group"]] = group["counts_by_rank"][str(rank)]
        if any(kind not in ("kernel", "memcpy", "memset") or type(count) is not int or count < 0
               for kind, count in expected[group["group"]].items()):
            raise ValueError("Fake policy counts must be exact nonnegative activity counts")
        sources[group["group"]] = group["source"]
    for activity in step["unknown_activities"]:
        names = provenance_names(activity, step)
        non_step_names = names - {step["label"]}
        candidates = []
        for group in policy["groups"]:
            selector = group["selector"]
            position = selector["position"]
            if position not in ("before_forward", "before_optimizer", "after_optimizer", "step"):
                raise ValueError("Unsupported fake provenance position: " + position)
            launch = activity["launch_ns"]
            placed = (position == "step" or
                      position == "before_forward" and forwards and launch < forwards[0][0] or
                      position == "before_optimizer" and optimizer and launch < optimizer[0] or
                      position == "after_optimizer" and optimizer and launch >= optimizer[1])
            required = selector.get("required_ranges")
            if selector.get("exact_ranges"):
                ranges_match = bool(required) and non_step_names == set(required)
            else:
                ranges_match = bool(required) and set(required) <= names
            if names and placed and activity["activity"] == selector["activity"] and ranges_match:
                candidates.append(group["group"])
        if len(candidates) == 1:
            assigned[activity["activity"], activity["activity_id"]] = candidates[0]
    return residual_report(step, expected, assigned, sources, policy["evidence"])


def explain_case(step, rank, case, capture_kind, policy=None):
    from target_timing_cases import get_case

    case = get_case(case)
    selected = policy if policy is not None else case.residual_policies[capture_kind]
    if selected == "dense":
        if case.family != "dense" or capture_kind != "native":
            raise ValueError("Dense native residual groups cannot qualify another case/capture")
        return explain_native(step, rank)
    if selected is None:
        result = residual_report(step, {}, {}, {}, "No accepted case-specific residual policy.")
        result.update(policy_applied=False, qualified=False, case=case.name, capture_kind=capture_kind)
        return result
    if isinstance(selected, Path):
        selected = json.loads(selected.read_text())
    if not isinstance(selected, dict) or selected.get("case") != case.name:
        raise ValueError("Residual policy must be bound to this case")
    result = explain_fake(step, rank, selected, capture_kind)
    result.update(policy_applied=True, case=case.name, capture_kind=capture_kind)
    return result
