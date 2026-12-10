"""Repetition-local Q6 arithmetic and descriptive Dense comparison tables."""

from collections import Counter, defaultdict
import json
import math
from statistics import median

from analyze_old_dense_native_controls import PHASE_OPERATIONS
from target_timing_cases import get_case


PHASES = ("total", *PHASE_OPERATIONS)


def error(actual, predicted, limit):
    if not all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
               for value in (actual, predicted)):
        raise ValueError("Q6 times must be finite nonnegative milliseconds")
    absolute = abs(predicted - actual)
    relative = absolute / actual if actual else None
    return {"actual_ms": actual, "predicted_ms": predicted, "absolute_error_ms": absolute,
            "relative_error": relative, "relative_error_percent": relative * 100 if relative is not None else None,
            "limit": limit, "within_tolerance": relative is not None and relative <= limit,
            "verdict": "UNDEFINED" if relative is None else "PASS" if relative <= limit else "FAIL"}


def spread(values):
    values = list(values)
    if not values:
        raise ValueError("Cannot summarize an empty window")
    return {"median_ms": median(values), "min_ms": min(values), "max_ms": max(values),
            "range_ms": max(values) - min(values), "count": len(values)}


def descriptive(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    result = []
    for identity, windows in sorted(grouped.items()):
        record = dict(zip(keys, identity))
        record.update(repetitions=[row["repetition"] for row in windows],
                      three_repetitions=len(windows) == 3,
                      actual=spread(row["actual_ms"] for row in windows),
                      predicted=spread(row["predicted_ms"] for row in windows),
                      descriptive_only=True)
        record["comparison"] = error(record["actual"]["median_ms"], record["predicted"]["median_ms"], windows[0]["limit"])
        result.append(record)
    return result


def compare_compute(native, fake, repetitions=(0, 1, 2), case="dense"):
    case = get_case(case)
    rows = []
    for repetition in repetitions:
        actual = next(row for row in native["repetitions"] if row["repetition"] == repetition)
        predicted = next(row for row in fake["repetitions"] if row["repetition"] == repetition)
        for capture in (actual, predicted):
            if sorted(row["rank"] for row in capture["ranks"]) != list(range(case.world)):
                raise ValueError("Compute comparison needs exactly every case rank")
        for rank in range(case.world):
            native_rank = next(row for row in actual["ranks"] if row["rank"] == rank)
            fake_rank = next(row for row in predicted["ranks"] if row["rank"] == rank)
            samples_actual = {row["ordinal"]: row for row in native_rank["samples"]}
            samples_predicted = {row["ordinal"]: row for row in fake_rank["samples"]}
            if set(samples_actual) != set(range(5, 15)) or set(samples_predicted) != set(range(5, 15)):
                raise ValueError("Compute comparison needs ten matched samples on every rank")
            for phase in PHASES:
                values_actual = [row["compute"]["active_ms"] if phase == "total" else row["phases"][phase]["active_ms"]
                                 for row in samples_actual.values()]
                values_predicted = [row["compute"]["active_ms"] if phase == "total" else row["phases"][phase]["active_ms"]
                                    for row in samples_predicted.values()]
                comparison = error(median(values_actual), median(values_predicted), 0.05)
                qualified = (actual["complete_steps"] and predicted["complete_steps"]
                             and actual["orphan_correlation_count"] == predicted["orphan_correlation_count"] == 0
                             and all(row["qualified"] for row in (*samples_actual.values(), *samples_predicted.values())))
                row = {"repetition": repetition, "rank": rank, "phase": phase, **comparison,
                       "qualified": qualified, "actual_spread": spread(values_actual),
                       "predicted_spread": spread(values_predicted), "samples": []}
                if case.family != "dense":
                    row["case"] = case.name
                for ordinal in range(5, 15):
                    actual_sample, predicted_sample = samples_actual[ordinal], samples_predicted[ordinal]
                    actual_ms = actual_sample["compute"]["active_ms"] if phase == "total" else actual_sample["phases"][phase]["active_ms"]
                    predicted_ms = predicted_sample["compute"]["active_ms"] if phase == "total" else predicted_sample["phases"][phase]["active_ms"]
                    row["samples"].append({"ordinal": ordinal, **error(actual_ms, predicted_ms, 0.05)})
                if not qualified:
                    row["verdict"] = "UNQUALIFIED"
                rows.append(row)
    return {"rows": rows, "descriptive": descriptive(rows, ("rank", "phase")),
            "complete": tuple(repetitions) == (0, 1, 2),
            "passed": tuple(repetitions) == (0, 1, 2) and all(row["verdict"] == "PASS" for row in rows)}


def compare_steps(samples, repetitions=(0, 1, 2), case="dense"):
    case = get_case(case)
    grouped = defaultdict(list)
    for sample in samples:
        grouped[sample["mode"], sample["repetition"]].append(sample)
    rows = []
    for (mode, repetition), values in sorted(grouped.items()):
        if sorted(row["ordinal"] for row in values) != list(range(5, 15)):
            raise ValueError("Step comparison must retain every measured sample exactly once")
        row = {"mode": mode, "repetition": repetition,
               **error(median(sample["actual_ms"] for sample in values), median(sample["predicted_ms"] for sample in values), 0.10),
               "actual_spread": spread(sample["actual_ms"] for sample in values),
               "predicted_spread": spread(sample["predicted_ms"] for sample in values),
               "samples": [{**sample, **error(sample["actual_ms"], sample["predicted_ms"], 0.10)} for sample in values],
               "diagnostic": mode != "event_on"}
        row["samples_above_limit"] = sum(not sample["within_tolerance"] for sample in row["samples"])
        if case.family != "dense":
            row["case"] = case.name
        rows.append(row)
    formal = [row for row in rows if row["mode"] == "event_on"]
    complete = sorted(row["repetition"] for row in formal) == [0, 1, 2] and tuple(repetitions) == (0, 1, 2)
    return {"rows": rows, "descriptive": descriptive(rows, ("mode",)), "complete": complete,
            "passed": complete and all(row["verdict"] == "PASS" for row in formal)}


def _overlap_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in (start, end)) or end < start:
            raise ValueError("Overlap intervals must have finite ordered boundaries")
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


_BUCKET_LAYOUT_FIELDS = ("bucket_id", "bucket_offset", "comm_func", "bucket_numel", "bucket_numel_unpadded",
                         "param_count", "grad_dtype")


def _bucket_identity(metadata):
    """Match physical layout; target_start_grad_sync numbers groups in first-observed order."""
    result = {key: metadata[key] for key in _BUCKET_LAYOUT_FIELDS}
    if metadata.get("launch_source") != "target_start_grad_sync":
        result["buffer_id"] = metadata["buffer_id"]
    result["group_ranks"] = sorted(metadata["group_ranks"])
    return result


def _rank_overlap(rank, *, native):
    intervals = rank.get("compute_intervals_ms")
    if intervals is None:
        intervals = [(op["join_time"], op["finish_time"]) for op in rank["compute"]
                     if op["name"] != "dp_allreduce"]
    compute = _overlap_intervals(intervals)
    commands = defaultdict(list)
    for op in rank["compute"]:
        if op.get("cmd_uid"):
            commands[op["cmd_uid"]].append(op)
    buckets = []
    for op in rank["communication"]:
        metadata = op.get("trace_metadata", {})
        if metadata.get("trace_event_type") != "ddp_grad_comm":
            continue
        if native and (metadata.get("timing_domain") != "actual" or metadata.get("metadata_only") is not False):
            raise ValueError("Native overlap comparison requires actual bucket observations")
        start, end = op["join_time"], op["finish_time"]
        _overlap_intervals([(start, end)])
        trigger_uid = metadata["trigger_cmd_uid"]
        triggers = commands[trigger_uid]
        if len(triggers) != 1:
            raise ValueError(f"Bucket {metadata['comm_uid']} needs exactly one trigger {trigger_uid}")
        trigger = triggers[0]
        duration = end - start
        hidden = sum(max(0.0, min(end, right) - max(start, left)) for left, right in compute)
        record = {"identity": _bucket_identity(metadata), "buffer_id": metadata["buffer_id"],
            "comm_uid": metadata["comm_uid"],
            "trigger_cmd_uid": trigger_uid, "trigger_name": trigger["name"],
            "trigger_start_ms": trigger["join_time"], "start_ms": start, "finish_ms": end,
            "launch_offset_ms": start - trigger["join_time"], "duration_ms": duration,
            "hidden_ms": hidden, "hidden_share": hidden / duration if duration else None,
            "exposed_ms": max(0.0, duration - hidden)}
        if native:
            record.update(capture_launch_timestamp_ms=metadata["launch_timestamp_ms"],
                          capture_completion_observed_timestamp_ms=metadata["completion_observed_timestamp_ms"])
            for field in ("launch_marker_start_ns", "profile_minus_capture_launch_ms"):
                if field in op:
                    record[field] = op[field]
        buckets.append(record)
    buckets.sort(key=lambda row: (row["start_ms"], row["comm_uid"]))
    intersections = []
    for index, left in enumerate(buckets):
        for right in buckets[index + 1:]:
            intersection = min(left["finish_ms"], right["finish_ms"]) - max(left["start_ms"], right["start_ms"])
            if intersection > 0:
                intersections.append({"left_comm_uid": left["comm_uid"], "right_comm_uid": right["comm_uid"],
                    "start_ms": max(left["start_ms"], right["start_ms"]),
                    "finish_ms": min(left["finish_ms"], right["finish_ms"]), "intersection_ms": intersection})
    duration = sum(row["duration_ms"] for row in buckets)
    hidden = sum(row["hidden_ms"] for row in buckets)
    return {"bucket_count": len(buckets), "buckets": buckets,
            "serialization_intersections": intersections, "serialized": not intersections,
            "totals": {"duration_ms": duration, "hidden_ms": hidden,
                       "exposed_ms": sum(row["exposed_ms"] for row in buckets),
                       "hidden_share": hidden / duration if duration else None}}


def compare_overlap(native_ranks, simulation, case="dense_overlap"):
    """Compare each rank's buckets without thresholds or cross-rank averaging."""
    case = get_case(case)
    if not case.overlap_grad_reduce:
        raise ValueError("Overlap structure requires a registered overlap case")
    simulated_ranks = simulation["ranks"]
    for ranks in (native_ranks, simulated_ranks):
        if sorted(row["rank"] for row in ranks) != list(range(case.world)):
            raise ValueError("Overlap comparison needs exactly every case rank")
    result = []
    for rank in range(case.world):
        actual = _rank_overlap(next(row for row in native_ranks if row["rank"] == rank), native=True)
        predicted = _rank_overlap(next(row for row in simulated_ranks if row["rank"] == rank), native=False)
        by_identity = []
        duplicate_uids = []
        for source in (actual, predicted):
            grouped = defaultdict(list)
            uids = Counter(row["comm_uid"] for row in source["buckets"])
            duplicate_uids.append(sorted(uid for uid, count in uids.items() if count != 1))
            for row in source["buckets"]:
                key = json.dumps(row["identity"], sort_keys=True)
                grouped[key].append(row)
            by_identity.append(grouped)
        native_by_id, simulated_by_id = by_identity
        missing = [json.loads(key) for key in sorted(native_by_id.keys() - simulated_by_id.keys())]
        unexpected = [json.loads(key) for key in sorted(simulated_by_id.keys() - native_by_id.keys())]
        duplicates = {label: [json.loads(key) for key, rows in grouped.items() if len(rows) != 1]
                      for label, grouped in zip(("native", "simulated"), by_identity)}
        matched = []
        for key in sorted(native_by_id.keys() & simulated_by_id.keys()):
            if len(native_by_id[key]) != 1 or len(simulated_by_id[key]) != 1:
                continue
            native_bucket, simulated_bucket = native_by_id[key][0], simulated_by_id[key][0]
            metrics = ("launch_offset_ms", "duration_ms", "hidden_ms", "hidden_share", "exposed_ms")
            matched.append({"identity": json.loads(key), "native": native_bucket, "simulated": simulated_bucket,
                "delta": {metric: (simulated_bucket[metric] - native_bucket[metric]
                                   if native_bucket[metric] is not None and simulated_bucket[metric] is not None else None)
                          for metric in metrics}})
        # Renumbering may neither split a native bucket group nor merge distinct groups.
        pairs = {(m["native"]["buffer_id"], m["simulated"]["buffer_id"]) for m in matched}
        bijective = len({n for n, _ in pairs}) == len(pairs) == len({s for _, s in pairs})
        exact = bool(actual["bucket_count"]) and bijective and not (
            missing or unexpected or any(duplicates.values()) or any(duplicate_uids))
        result.append({"rank": rank, "native": actual, "simulated": predicted,
            "matched_buffer_id_pairs": sorted(pairs), "matched_buffer_ids_bijective": bijective,
            "bucket_count_delta": predicted["bucket_count"] - actual["bucket_count"],
            "exact_bucket_match": exact, "missing_buckets": missing, "unexpected_buckets": unexpected,
            "duplicate_buckets": duplicates,
            "duplicate_comm_uids": dict(zip(("native", "simulated"), duplicate_uids)), "matched_buckets": matched,
            "totals_delta": {metric: (predicted["totals"][metric] - actual["totals"][metric]
                                      if predicted["totals"][metric] is not None and actual["totals"][metric] is not None else None)
                             for metric in actual["totals"]}})
    return {"ranks": result, "exact_bucket_match": all(row["exact_bucket_match"] for row in result),
            "simulated_serialized": all(row["simulated"]["serialized"] for row in result),
            "thresholds": None,
            "identity_fields": ["rank", *_BUCKET_LAYOUT_FIELDS, "group_ranks"],
            "buffer_id_rule": "target_start_grad_sync: one-to-one renumbering; otherwise: exact buffer_id",
            "hidden_share_definition": "Intersection with same-rank compute interval union divided by bucket duration; totals sum bucket milliseconds within each rank. Zero-duration share is null.",
            "simulated_compute_basis": "Compute timeline intervals (including compute sub-operations); DP wait envelopes excluded."}


def render_markdown(report):
    def number(value):
        return "undefined" if value is None else f"{value:.6f}"

    def percentage(value):
        return "undefined" if value is None else f"{value:.6f}%"

    case = get_case(report.get("case", "dense"))
    title = "Dense" if case.family == "dense" else case.name
    lines = [f"# Target {title} Q6 Analysis", "", report["scope"], "",
             "Verdicts use ten-sample within-repetition medians, separately for every rank and phase. All sample errors and spreads remain in JSON; no sample is trimmed. Across-repetition medians are descriptive only.", "",
             "## Phase Membership", "", "| Phase | CMD operations (identical on fake and native) |",
             "| --- | --- |"]
    lines.extend(f"| {phase} | {', '.join(sorted(operations))} |" for phase, operations in case.phases.items())
    lines.extend(["", "Total is the independent complete-step compute interval union, not the sum of phase medians. Out-of-CMD work never enters phases or total.", "", "## Residual Attribution", "",
                  "| Capture | Rep | Rank | Group/source | Count | GPU sum ms | GPU union ms | Exact |",
                  "| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |"])
    for kind, capture in report.get("attribution", {}).items():
        for repetition in capture["repetitions"]:
            for rank in repetition["ranks"]:
                grouped = defaultdict(list)
                for sample in rank["samples"]:
                    for group in sample.get("residual", {}).get("groups", []):
                        grouped[group["group"]].append(group)
                for name, groups in grouped.items():
                    counts = sorted({group["count"] for group in groups})
                    lines.append(f"| {kind} | {repetition['repetition']} | {rank['rank']} | {name}: {groups[0]['source']} | {counts} per sample | {number(median(group['gpu_activity_ms'] for group in groups))} | {number(median(group['active_ms'] for group in groups))} | {all(group['exact_counts'] for group in groups)} |")
                unexplained = sum(sample.get("residual", {}).get("unexplained_activity_count", sample["unknown_activity_count"]) for sample in rank["samples"])
                gpu = [sample["residual"]["unexplained_gpu"] for sample in rank["samples"] if "residual" in sample]
                gpu_sum = number(sum(row["gpu_activity_ms"] for row in gpu)) if gpu else "—"
                gpu_union = number(sum(row["active_ms"] for row in gpu)) if gpu else "—"
                lines.append(f"| {kind} | {repetition['repetition']} | {rank['rank']} | unexplained (whole window) | {unexplained} | {gpu_sum} | {gpu_union} | {unexplained == 0} |")
    lines.extend(["", "## Native GPU-Active Reference", "", "| Capture | Rep | Rank | Phase | GPU active ms | Qualified |",
                  "| --- | ---: | ---: | --- | ---: | --- |"])
    for kind, capture in report.get("attribution", {}).items():
        if not kind.startswith("native"):
            continue
        for repetition in capture["repetitions"]:
            for rank in repetition["ranks"]:
                for phase in PHASES:
                    value = rank["compute_active_median_ms"] if phase == "total" else rank["phase_active_medians_ms"][phase]
                    lines.append(f"| {kind} | {repetition['repetition']} | {rank['rank']} | {phase} | {number(value)} | {all(sample['qualified'] for sample in rank['samples'])} |")
    lines.extend(["", "## Compute Verdicts", "", "| Rep | Rank | Phase | Fake active ms | Native active ms | Absolute error ms | Relative error | Q6 ≤5% |",
                  "| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |"])
    for row in report.get("compute", {}).get("rows", []):
        lines.append(f"| {row['repetition']} | {row['rank']} | {row['phase']} | {number(row['predicted_ms'])} | {number(row['actual_ms'])} | {number(row['absolute_error_ms'])} | {percentage(row['relative_error_percent'])} | {row['verdict']} |")
    lines.extend(["", "## Explanatory Compute (Not Verdicts)", "", "| Comparison | Rep | Rank | Phase | Predicted ms | Actual ms | Absolute difference ms | Relative difference |",
                  "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |"])
    for row in report.get("explanatory_compute", []):
        lines.append(f"| {row['comparison']} | {row['repetition']} | {row['rank']} | {row['phase']} | {number(row['predicted_ms'])} | {number(row['actual_ms'])} | {number(row['absolute_error_ms'])} | {percentage(row['relative_error_percent'])} |")
    lines.extend(["", "## Complete-Step Simulation", "", "| Input | Rep | Predicted ms | Native off ms | Absolute error ms | Relative error | Median ≤10% | Samples above 10% |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |"])
    for row in report.get("steps", {}).get("rows", []):
        lines.append(f"| {row['mode']} | {row['repetition']} | {number(row['predicted_ms'])} | {number(row['actual_ms'])} | {number(row['absolute_error_ms'])} | {percentage(row['relative_error_percent'])} | {row['verdict']} | {row['samples_above_limit']}/10 |")
    for row in report.get("partial_formal_preview", {}).get("rows", []):
        lines.append(f"| PARTIAL PREVIEW {row['mode']} | {row['repetition']} | {number(row['predicted_ms'])} | {number(row['actual_ms'])} | {number(row['absolute_error_ms'])} | {percentage(row['relative_error_percent'])} | {row['verdict']} (not formal acceptance) | {row['samples_above_limit']}/10 |")
    lines.extend(["", "## Descriptive Median of Repetition Medians", "", "| Quantity | Predicted ms | Predicted min–max ms | Actual ms | Actual min–max ms | Three repetitions |",
                  "| --- | ---: | --- | ---: | --- | --- |"])
    for section in ("compute", "steps"):
        for row in report.get(section, {}).get("descriptive", []):
            identity = row.get("mode", f"rank{row.get('rank')} {row.get('phase')}")
            actual, predicted = row["actual"], row["predicted"]
            lines.append(f"| {identity} | {number(predicted['median_ms'])} | {number(predicted['min_ms'])}–{number(predicted['max_ms'])} | {number(actual['median_ms'])} | {number(actual['min_ms'])}–{number(actual['max_ms'])} | {row['three_repetitions']} |")
    if "overlap_structure" in report:
        structure = report["overlap_structure"]
        lines.extend(["", "## Overlap Structure", "",
            "Per-rank, per-step observations; deltas are simulated minus native. No structural error thresholds are assigned. Full per-bucket offsets, hidden shares, interval intersections and unmatched identities remain in JSON.",
            "", structure["native_timing_basis"], "",
            "| Rep | Sample | Rank | Native buckets | Simulated buckets | Exact identities | Native hidden/total ms | Simulated hidden/total ms | Hidden share delta | Simulated intersections |",
            "| ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |"])
        for sample in structure["samples"]:
            for row in sample["ranks"]:
                actual, predicted = row["native"], row["simulated"]
                lines.append(f"| {sample['repetition']} | {sample['ordinal']} | {row['rank']} | {actual['bucket_count']} | {predicted['bucket_count']} | {row['exact_bucket_match']} | {number(actual['totals']['hidden_ms'])}/{number(actual['totals']['duration_ms'])} | {number(predicted['totals']['hidden_ms'])}/{number(predicted['totals']['duration_ms'])} | {number(row['totals_delta']['hidden_share'])} | {len(predicted['serialization_intersections'])} |")
    lines.extend(["", "## Qualification and Limitations", "", f"Q6 complete: {report.get('q6_complete', False)}; Q6 passed: {report.get('q6_passed', False)}."])
    lines.extend("- " + limitation for limitation in report.get("limitations", []))
    return "\n".join(lines) + "\n"
