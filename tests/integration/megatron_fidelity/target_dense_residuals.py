"""Fail-closed, launch-provenance residual accounting for target Dense captures."""

from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from analyze_nsys_launches import breakdown, summarize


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


def provenance_stack(activity, step):
    names = []
    for scope in activity.get("enclosing_nvtx", []):
        if not isinstance(scope, dict):
            return []
        if (scope.get("tid") != activity.get("launch_tid")
                or not scope["start"] <= activity["launch_ns"] < scope["end"]):
            return []
        names.append(re.split(r",\s*(?:seq|op_id)\s*=", scope["text"], maxsplit=1)[0])
    if (activity.get("op") is not None or activity.get("cmd_uid") is not None
            or activity.get("kind") is not None
            or activity.get("launch_tid") != step.get("global_tid")
            or not step.get("start_ns", 0) <= activity["launch_ns"] < step.get("end_ns", 0)
            or step["label"] not in names
            or any(name.startswith(("cmd_trace|", "scaling_replay_io|", "autograd::")) for name in names)):
        return []
    return names


def provenance_names(activity, step):
    return set(provenance_stack(activity, step))


# The keys are adjacent outermost CMD ranges on the training thread. Entered commands
# carry their microbatch; a phase-only call is numbered within its operation and phase.
def cp2_bookkeeping_positions(rank):
    zeros = ('token_initialization', 'kernel', ('aten::zeros', 'aten::zero_', 'aten::fill_'))
    add = ('token_accumulation', 'kernel', ('aten::add_',))

    def scalar(group, op):
        stack = ('aten::item', 'aten::_local_scalar_dense') if op == 'read' else ('aten::to', 'aten::_to_copy', 'aten::copy_')
        return group, 'memcpy', stack

    reductions = [f'all_reduce.comm#{i}' for i in range(4)]
    pipeline = [f'_communicate.comm#{i}' for i in range(4)]
    broadcast = 'broadcast.comm#0'
    positions = {
        ('optimizer_step.compute#1', 'get_batch[0]' if rank == 0 else pipeline[0]): [zeros],
        ('dp_allreduce[0]', reductions[0]): [scalar('rerun_decision', 'construct')],
        (reductions[0], broadcast): [scalar('rerun_decision', 'read'), scalar('samples_seen', 'construct')],
        (broadcast, 'optimizer_step[0]'): [scalar('samples_seen', 'read')],
        ('optimizer_step[0]', reductions[1]): [scalar('observer_norm', 'read'), scalar('update_success', 'construct')],
        (reductions[1], reductions[2]): [scalar('update_success', 'read'), scalar('norm_statistic', 'read'),
                                 scalar('norm_statistic', 'construct')],
        (reductions[2], 'step_end' if rank == 0 else reductions[3]): [scalar('norm_statistic', 'read')] * 2,
    }
    if rank == 0:
        positions[pipeline[0], 'get_batch[1]'] = [add]
        for mb in (1, 2, 3):
            positions[f'forward_step[{mb}]', pipeline[mb]] = [add]
    elif rank == 3:
        for mb in range(4):
            positions[f'loss_func[{mb}]', f'backward_step[{mb}]'] = [add]
        positions[reductions[2], reductions[3]] += [('loss_reporting', 'kernel', ('aten::vstack', 'aten::cat')),
                                             ('loss_reporting', 'kernel', ('aten::sum',))]
        positions[reductions[3], 'step_end'] = [('loss_reporting', 'kernel', ('aten::div',))]
    else:
        raise ValueError(f'Unregistered CP2 bookkeeping rank {rank}')
    return positions


def diagnostic_bookkeeping(step, commands, residuals, diagnostic):
    """Witness the exact sequence in each registered CP2 schedule gap before excluding any row."""
    def missing(row):
        raise ValueError(f'CP budget: missing launch provenance for correlation {row["correlation_id"]} '
                         f'tid {row["launch_tid"]} (no unique step bookkeeping witness)')

    rank = diagnostic['rank']
    if not diagnostic.get('training_schedule') or rank not in (0, 3):
        if residuals:
            missing(residuals[0])
        return []
    if not diagnostic.get('observed_phases'):
        raise ValueError('CP budget: unregistered training schedule capture')
    expected = cp2_bookkeeping_positions(rank)
    edges = [(step['start_ns'], step['start_ns'], 'step_start')]
    occurrences = Counter()
    coordinate = str(rank), str(rank // diagnostic['degree']), step['label'].rsplit('sample=', 1)[1]
    for r in sorted(commands, key=lambda r: (r['start'], -r['end'])):
        if r['start'] < edges[-1][1]:
            if r['end'] > edges[-1][1]:
                raise ValueError('CP budget: crossing training schedule ranges')
            continue
        f = r['fields']
        if (f['rank'], f['stage'], f['iter']) != coordinate or not f.get('cmd_uid'):
            raise ValueError(f'CP budget: unbound training schedule boundary {f}')
        if 'phase' in f:
            key = f"{f['op']}.{f['phase']}"
            name = f'{key}#{occurrences[key]}'
            occurrences[key] += 1
        else:
            name = f"{f['op']}[{f['batch']}]"
        edges.append((r['start'], r['end'], name))
    edges.append((step['end_ns'], step['end_ns'], 'step_end'))
    starts = [a for a, _, _ in edges]
    gaps = Counter((a[2], b[2]) for a, b in zip(edges, edges[1:]))
    placed = defaultdict(list)
    for row in sorted(residuals, key=lambda r: r['launch_ns']):
        i = bisect_right(starts, row['launch_ns']) - 1
        position = edges[i][2], edges[i+1][2]
        scopes = row.get('enclosing_nvtx', [])
        stack = provenance_stack(row, step)
        if (not stack or stack[-1] != step['label'] or position not in expected
                or any(not edges[i][1] <= s['start'] < s['end'] <= edges[i+1][0] for s in scopes[:-1])
                or any(not b['start'] <= a['start'] < a['end'] <= b['end'] for a, b in zip(scopes, scopes[1:]))):
            missing(row)
        placed[position].append((row, tuple(reversed(stack[:-1]))))

    grouped = defaultdict(list)
    for position, specs in expected.items():
        rows = placed[position]
        if gaps[position] != 1 or len(rows) != len(specs):
            raise ValueError(f'CP budget: rank {rank} bookkeeping {position}: expected one gap with {len(specs)} '
                             f'activities, found {gaps[position]} gaps and {len(rows)} activities')
        previous = None
        for index, ((row, stack), (group, activity, ancestry)) in enumerate(zip(rows, specs)):
            if row['launch_ns'] == previous or row['activity'] != activity or stack != ancestry:
                missing(row)
            previous = row['launch_ns']
            row['bookkeeping'] = dict(group=group, ancestry=stack, position=dict(after=position[0], before=position[1], ordinal=index))
            grouped[group].append(row)
    return [dict(group=group, source=NATIVE_SOURCES[group], count=len(rows), **summarize(rows),
                 activities=[dict(position=r['bookkeeping']['position'], ancestry=r['bookkeeping']['ancestry'], **{key: r[key] for key in
                             ('activity', 'activity_id', 'correlation_id', 'launch_tid', 'launch_ns', 'start_ns', 'end_ns')})
                             for r in rows]) for group, rows in grouped.items()]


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
    coordinate = re.fullmatch(r"dense_native_sample\|rank=(\d+)\|sample=(\d+)", step["label"])
    if coordinate is None:
        raise ValueError("Native Dense residual policy requires a rank/sample step label")
    sample = int(coordinate[2])
    if (int(coordinate[1]) != rank or step.get("rank", rank) != rank
            or step.get("ordinal", sample) != sample):
        raise ValueError("Native Dense residual step coordinate mismatch")
    expected_coordinate = str(rank), str(rank // 2), str(sample)
    for phase_index, scope in enumerate(step["phase_ranges"]):
        if not scope["text"].startswith("cmd_trace|"):
            continue
        parsed = breakdown.parse_cmd_nvtx_label(scope["text"], "cmd_trace")
        if (parsed is None or "phase" not in parsed or parsed != scope["fields"]
                or (parsed.get("rank"), parsed.get("stage"), parsed.get("iter")) != expected_coordinate):
            error = ValueError("Native Dense residual CMD phase coordinate mismatch")
            error.phase_context = dict(index=phase_index, scope=scope, parsed_fields=parsed,
                                       expected_fields=dict(zip(("rank", "stage", "iter"), expected_coordinate)))
            raise error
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
    scalar_sources = policy.get("scalar_sources", {})
    if scalar_sources:
        from expert_overlap_scalars import ROLES
        coordinate = re.fullmatch(r"dense_native_sample\|rank=(\d+)\|sample=(\d+)", step["label"])
        if (policy.get("case") != "expert_replicas_overlap" or set(scalar_sources) != ROLES.keys()
                or not all(isinstance(source, str) and source.strip() for source in scalar_sources.values())
                or expected.keys() & scalar_sources.keys() or not coordinate or int(coordinate[1]) != rank
                or step.get("rank", rank) != rank or int(coordinate[2]) != step.get("ordinal", int(coordinate[2]))):
            raise ValueError("Expert overlap scalar evidence requires its four distinct sources and matching rank/step")
        sources.update(scalar_sources)
        for role in scalar_sources:
            expected[role] = {"kernel": 1, "memcpy": 3 if role == "grad_norm" else 2}
    for activity in step["unknown_activities"]:
        names = provenance_names(activity, step)
        non_step_names = names - {step["label"]}
        role = activity.get("residual_role")
        candidates = [role] if names and role in scalar_sources else []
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
