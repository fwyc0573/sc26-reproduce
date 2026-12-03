"""Offline arithmetic diagnosis of retained calibration JSON; never a formal verdict.

Only the standard library and the CPU-only ClockMap arithmetic are imported. Input
files are authenticated against the supplied original manifest before JSON parsing.
No capture, SQLite query, native workload, acceptance reader, or fitting is run.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys

from cp_p2p_protocol import ClockMap, DRIFT_PPM


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distribution(values):
    """Use exact extrema/median and nearest-rank percentiles, with no trimming."""
    values = sorted(values)
    return {
        "count": len(values), "min": values[0], "median": statistics.median(values),
        "p90_nearest_rank": values[(9 * len(values) + 9) // 10 - 1],
        "p95_nearest_rank": values[(95 * len(values) + 99) // 100 - 1],
        "max": values[-1],
    }


def raw_constraint(clock, marker):
    x, y = marker["gpu_ns"]
    a, b = marker["raw_ns"]
    q = clock.gpu_resolution_ns
    return x, y, a - clock.host(x)[1] - q, b - clock.host(y)[0] + q


def api_constraint(clock, marker):
    x, y = marker["gpu_ns"]
    a, b = marker["api_bracket_ns"]
    q = clock.gpu_resolution_ns
    return x, y, a - x - q, b - y + q


def intersection(first, second):
    return [max(first[0], second[0]), min(first[1], second[1])]


def contains(outer, inner):
    return outer[0] <= inner[0] <= inner[1] <= outer[1]


def endpoint_terms(clock, t, names):
    """Identify the actual constraining anchor, not a sum of all drift terms."""
    terms = []
    for (a, b, lo, hi), name in zip(clock.gpu_anchors, names):
        distance = max(abs(t - a), abs(t - b))
        rate = (distance * clock.ppm + 999_999) // 1_000_000
        drift = rate + clock.resolution
        terms.append({"anchor": name, "anchor_interval_ns": [lo, hi],
                      "max_distance_ns": distance, "rate_allowance_ns": rate,
                      "raw_rounding_ns": clock.resolution,
                      "lower_ns": lo - drift, "upper_ns": hi + drift})
    lower = max(terms, key=lambda row: row["lower_ns"])
    upper = min(terms, key=lambda row: row["upper_ns"])
    bound = [lower["lower_ns"], upper["upper_ns"]]
    check(bound == clock.residual(t), "independent cone arithmetic mismatch")
    return {"timestamp_ns": t, "interval_ns": bound, "lower": lower, "upper": upper}


def analyze_endpoint(row, recorded, constraints):
    c = row["calibration"]
    key = row["rank"], row["slot"]
    times, markers = c["endpoint_ns"], c["markers"]
    check(times == sorted(set(times)) and c["span_ns"] == [times[0], times[-1]],
          f"invalid timestamp coverage: {key}")
    training = {name: m for name, m in markers.items() if name.startswith("train")}
    held = {name: m for name, m in markers.items() if name.startswith("held")}
    check(len(training) + len(held) == len(markers), f"unknown marker: {key}")
    clock = ClockMap(c["anchors"], c["raw_resolution_ns"])
    clock.calibrate(list(training.values()), list(held.values()))
    raw_only_slack = list(clock.held_slack)
    names = ["raw:" + name for name in training] + ["api:" + name for name in training]
    clock.gpu_anchors.extend(api_constraint(clock, m) for m in training.values())
    clock.held_slack = [0, 0]
    probe_rows = []
    all_constraint_intervals = []
    for name, marker in markers.items():
        raw = raw_constraint(clock, marker)
        api = api_constraint(clock, marker)
        observed = intersection(raw[2:], api[2:])
        check(observed[0] <= observed[1], f"empty observed marker interval: {key}/{name}")
        all_constraint_intervals.append(observed)
        saved = constraints[key + (name,)]
        check(saved["causal_residual_constraint_ns"] == list(api[2:]),
              f"saved causal constraint mismatch: {key}/{name}")
        x, y = marker["gpu_ns"]
        checks = {
            "gpu_extent_ns": y - x,
            "api_bracket_width_ns": marker["api_bracket_ns"][1] - marker["api_bracket_ns"][0],
            "raw_bracket_width_ns": marker["raw_ns"][1] - marker["raw_ns"][0],
            "launch_to_gpu_start_ns": x - marker["launch"]["start"],
            "gpu_end_to_fence_return_ns": marker["fence"]["end"] - y,
        }
        check(all(saved[k] == value for k, value in checks.items()),
              f"saved marker measurements mismatch: {key}/{name}")
        if name not in held:
            continue
        left, right = clock.residual(x), clock.residual(y)
        lo, hi = observed
        check(left[1] >= lo and right[0] <= hi,
              f"original held consistency check fails: {key}/{name}")
        slack = [max(0, left[0] - lo), max(0, hi - right[1])]
        clock.held_slack = [max(a, b) for a, b in zip(clock.held_slack, slack)]
        # Check both boundaries individually. These are interval constraints, not
        # measured point residuals. Nothing here adds held samples to training.
        left_overlap = intersection(left, observed)
        right_overlap = intersection(right, observed)
        probe_rows.append({
            "rank": key[0], "slot": key[1], "name": name,
            "condition": recorded["condition"], "gpu_ns": [x, y],
            "raw_constraint_ns": list(raw[2:]), "api_constraint_ns": list(api[2:]),
            "intersection_ns": observed, "width_ns": hi - lo,
            "training_at_start_ns": left, "training_at_end_ns": right,
            "original_consistency": True,
            "overlaps_both_training_intervals": left_overlap[0] <= left_overlap[1]
                and right_overlap[0] <= right_overlap[1],
            "contains_both_training_intervals": contains(observed, left) and contains(observed, right),
            "inside_both_training_intervals": contains(left, observed) and contains(right, observed),
            "slack_ns": slack, "contains_zero": lo <= 0 <= hi,
            **checks,
        })

    host = [clock.host(t) for t in times]
    host_envelope = [min(a - t for (a, _), t in zip(host, times)),
                     max(b - t for (_, b), t in zip(host, times))]
    bracket, raw = row["clock_range"], row["clock"]
    h_lo = clock.host(bracket["start"])[0]
    h_hi = clock.host(bracket["end"])[1]
    check(h_lo <= raw <= h_hi, f"issuer outside RAW map: {key}")
    shift = [raw - h_hi, raw - h_lo]
    offset = [host_envelope[0] + shift[0], host_envelope[1] + shift[1]]
    terms = [endpoint_terms(clock, t, names) for t in times]
    lower = min(terms, key=lambda r: r["interval_ns"][0])
    upper = max(terms, key=lambda r: r["interval_ns"][1])
    envelope = [lower["interval_ns"][0], upper["interval_ns"][1]]
    q, rounding = clock.gpu_resolution_ns, clock.resolution
    slack = clock.held_slack
    residual = [envelope[0] - slack[0] - q, envelope[1] + slack[1] + q]
    mixed = max(map(abs, residual)) + rounding
    host_width = offset[1] - offset[0]
    actual = {"host_offset_ns": offset, "residual_ns": residual,
              "held_slack_ns": slack, "drift_ppm": clock.ppm,
              "gpu_resolution_ns": q, "same_device_error_ns": q,
              "host_gpu_error_ns": mixed, "isolation_error_ns": mixed + host_width}
    for field, value in actual.items():
        check(value == c[field], f"certificate mismatch: {key}/{field}: {value} != {c[field]}")
        if field in recorded:
            check(value == recorded[field], f"measurement mismatch: {key}/{field}")
    check(host_width == recorded["host_offset_width_ns"], f"host width mismatch: {key}")
    check(len(times) == recorded["endpoint_count"] and len(training) == recorded["training_count"]
          and len(held) == recorded["held_out_count"], f"coverage mismatch: {key}")
    conditional_residual = [envelope[0] - q, envelope[1] + q]
    conditional_mixed = max(map(abs, conditional_residual)) + rounding
    check(contains(residual, conditional_residual), f"conditional envelope not nested: {key}")
    check(envelope[0] <= 0 <= envelope[1], f"signed contribution requires zero coverage: {key}")
    side = 0 if -residual[0] >= residual[1] else 1
    signed_training = -envelope[0] if side == 0 else envelope[1]
    contribution = {"training_cone": signed_training, "held_slack": slack[side],
                    "outer_marker_allowance": q, "raw_rounding": rounding}
    check(sum(contribution.values()) == mixed, f"additive decomposition mismatch: {key}")
    constant_interval = [max(a for a, _ in all_constraint_intervals),
                         min(b for _, b in all_constraint_intervals)]
    held_constant_interval = [max(p["intersection_ns"][0] for p in probe_rows),
                              min(p["intersection_ns"][1] for p in probe_rows)]
    summary = {
        "rank": key[0], "slot": key[1], "condition": recorded["condition"],
        "role": recorded["role"], "timestamp_count": len(times),
        "training_count": len(training), "held_count": len(held),
        "host_sampler_envelope_ns": host_envelope,
        "host_sampler_width_ns": host_envelope[1] - host_envelope[0],
        "issuer_translation_ns": shift, "issuer_translation_width_ns": shift[1] - shift[0],
        "issuer_nvtx_width_ns": bracket["end"] - bracket["start"],
        "host_offset_width_ns": host_width, "marker_max_extent_ns": q - 1,
        "marker_export_rounding_ns": 1, "raw_resolution_ns": rounding,
        "pre_held_training_envelope_ns": envelope,
        "pre_held_training_width_ns": envelope[1] - envelope[0],
        "training_abs_envelope_ns": max(map(abs, envelope)),
        "training_extreme_lower": lower, "training_extreme_upper": upper,
        "raw_only_held_slack_ns": raw_only_slack,
        "mixed_winning_side": "lower" if side == 0 else "upper",
        "mixed_additive_contributions_ns": contribution,
        "dominant_mixed_term": max(contribution, key=contribution.get),
        "held_added_to_scalar_mixed_ns": mixed - conditional_mixed,
        "conditional_residual_ns": conditional_residual,
        "conditional_host_gpu_error_ns": conditional_mixed,
        "conditional_isolation_error_ns": conditional_mixed + host_width,
        "all_marker_constant_residual_interval_ns": constant_interval,
        "held_only_constant_residual_interval_ns": held_constant_interval,
        "held_containing_both_training_intervals": sum(p["contains_both_training_intervals"] for p in probe_rows),
        "held_inside_both_training_intervals": sum(p["inside_both_training_intervals"] for p in probe_rows),
        "held_zero_slack_count": sum(p["slack_ns"] == [0, 0] for p in probe_rows),
        "held_max_slack_markers": [[p["name"] for p in probe_rows if p["slack_ns"][i] == slack[i]] for i in (0, 1)],
        **actual,
    }
    return summary, probe_rows


def necessary_predicates(witness, identity):
    """Reproduce the lead's literal necessary inequalities, not a policy verdict."""
    roles = ("partial.0", "partial.1", "correction.0", "correction.1")
    trials = {t["slot"]: t for t in witness["plan"]["trials"]}
    rows = {(int(rank), row["slot"]): row for rank, body in witness["ranks"].items()
            for row in body["invocations"]}
    tolerance = witness["plan"]["spec"]["control_tolerance_ns"]
    budget = witness["plan"]["spec"]["clock_error_ns"]

    def landmarks(row):
        result = {"clock_range.end": row["clock_range"]["end"], "post.end": row["post"]["end"],
                  "drain.start": row["drain"]["start"], "drain.end": row["drain"]["end"],
                  "join.end": row["join"]["end"]}
        for role in roles:
            items = row["roles"][role]
            result.update({role + ".launch": min(x["launch_ns"] for x in items),
                           role + ".api_end": max(x["api_end"] for x in items),
                           role + ".device_start": min(x["start_ns"] for x in items),
                           role + ".device_end": max(x["end_ns"] for x in items)})
        return {key: value - row["post"]["start"] for key, value in result.items()}

    controls, by_cell = [], {}
    for (rank, slot), row in rows.items():
        trial = trials[slot]
        by_cell.setdefault((rank, trial["mb"], trial["inv"]), {})[trial["condition"]] = row
    for (rank, mb, inv), conditions in sorted(by_cell.items()):
        early, sham = conditions["undisturbed"], conditions["sham"]
        a, b = landmarks(early), landmarks(sham)
        differences = {key: abs(a[key] - b[key]) for key in a}
        largest = max(differences.values())
        controls.append({"rank": rank, "microbatch": mb, "invocation": inv,
                         "early_slot": early["slot"], "sham_slot": sham["slot"],
                         "max_landmark_difference_ns": largest,
                         "limiting_landmarks": [key for key, value in differences.items() if value == largest],
                         "all_landmark_differences_ns": differences,
                         "nonnegative_error_cannot_satisfy_this_necessary_condition": largest >= tolerance,
                         "strict_error_ceiling_numerator_ns": tolerance - largest,
                         "strict_error_ceiling_denominator": 4})
    geometry = []
    for (rank, slot), row in sorted(rows.items()):
        g = row["device_calibration"]["same_device_error_ns"]
        left = [x for role in roles if role.endswith("0") for x in row["roles"][role] if x["activity"] == "kernel"]
        right = [x for role in roles if role.endswith("1") for x in row["roles"][role] if x["activity"] == "kernel"]
        margins = [min(a["end_ns"], b["end_ns"]) - max(a["start_ns"], b["start_ns"]) for a in left for b in right]
        geometry.append({"rank": rank, "slot": slot, "condition": trials[slot]["condition"],
                         "same_device_error_ns": g, "within_frozen_device_budget": g <= budget,
                         "kernel_pairs": len(margins), "largest_pair_margin_ns": max(margins),
                         "pairs_with_margin_above_twice_recorded_device_error": sum(m > 2 * g for m in margins)})
    check(len(controls) == 32 and len(geometry) == 96, "necessary-predicate coverage mismatch")
    return {"kind": "diagnostic-necessary-predicates-not-policy-verdict", "witness_sha256": identity,
            "frozen_clock_budget_ns": budget, "control_tolerance_ns": tolerance,
            "policy_error_strict_upper_bound_ns": tolerance // 4,
            "control_endpoints": controls, "device_geometry": geometry,
            "summary": {"control_endpoint_comparisons": len(controls),
                        "control_endpoint_obstructions_at_any_nonnegative_error": sum(
                            x["nonnegative_error_cannot_satisfy_this_necessary_condition"] for x in controls),
                        "max_control_landmark_difference_ns": max(x["max_landmark_difference_ns"] for x in controls),
                        "device_endpoints": len(geometry),
                        "within_frozen_device_budget": sum(x["within_frozen_device_budget"] for x in geometry),
                        "endpoints_with_pair_margin_above_twice_recorded_device_error": sum(
                            x["pairs_with_margin_above_twice_recorded_device_error"] > 0 for x in geometry),
                        "eligible_endpoints_with_such_pair": sum(x["within_frozen_device_budget"] and
                            x["pairs_with_margin_above_twice_recorded_device_error"] > 0 for x in geometry)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.analysis_dir.resolve()
    out = args.output_dir.resolve()
    check(out != root and root not in out.parents, "outputs must not enter immutable evidence directory")
    check(out.is_dir(), "output directory must already exist")
    manifest_path = root / "analysis_artifacts.sha256"
    entries = [line.split(maxsplit=1) for line in manifest_path.read_text().splitlines()]
    manifest = {Path(name): sha for sha, name in entries}
    check(len(entries) == len(manifest), "duplicate manifest path")
    filenames = {
        "measurements": "calibration_measurements_20261203cal02.json",
        "constraints": "calibration_marker_constraints_20261203cal02.json",
        "witness": "target_dense_te_cp2_s4096_pp4_det_late_peer_witness_20261203cal02.json",
        "previous_diagnosis": "calibration_clock_bound_diagnosis_20261203cal02.json",
    }
    inputs, identities = {}, {}
    for kind, name in filenames.items():
        path = root / name
        sha = digest(path)
        check(sha == manifest[path], f"retained manifest mismatch: {path}")
        identities[kind] = {"path": str(path), "sha256": sha, "bytes": path.stat().st_size}
        inputs[kind] = json.loads(path.read_text())
    measurements, witness = inputs["measurements"], inputs["witness"]
    check(identities["witness"]["sha256"] == measurements["witness_file_sha256"], "witness identity mismatch")
    check(witness["witness_sha256"] == measurements["witness_seal"], "recorded witness seal mismatch")
    indexed = {(r["rank"], r["slot"]): r for r in measurements["endpoints"]}
    constraints = {(r["rank"], r["slot"], r["name"]): r for r in inputs["constraints"]}
    check(len(indexed) == len(measurements["endpoints"]), "duplicate recorded endpoint")
    check(len(constraints) == len(inputs["constraints"]), "duplicate recorded probe")
    endpoints, held = [], []
    seen, seen_probes = set(), set()
    for rank, evidence in witness["ranks"].items():
        for row in evidence["invocations"]:
            key = row["rank"], row["slot"]
            check(key not in seen and int(rank) == key[0], "duplicate or misassigned witness endpoint")
            seen.add(key)
            seen_probes.update(key + (name,) for name in row["calibration"]["markers"])
            endpoint, probes = analyze_endpoint(row, indexed[key], constraints)
            endpoints.append(endpoint)
            held.extend(probes)
    check(seen == set(indexed) and seen_probes == set(constraints), "incomplete retained coverage")
    check(len(endpoints) == measurements["expected_endpoints"] == measurements["observed_endpoints"],
          "endpoint count does not match recorded expectation")
    check(sum(r["timestamp_count"] for r in endpoints) == measurements["endpoint_stamp_total"],
          "timestamp count does not match recorded total")
    endpoints.sort(key=lambda r: (r["rank"], r["slot"]))
    held.sort(key=lambda r: (r["rank"], r["slot"], r["name"]))
    previous = inputs["previous_diagnosis"]
    worst = max(endpoints, key=lambda r: r["host_gpu_error_ns"])
    check((worst["rank"], worst["slot"]) == (previous["rank"], previous["slot"]), "worst endpoint changed")
    check(worst["pre_held_training_envelope_ns"] == previous["training_cone_envelope_before_held_slack_and_resolution_ns"],
          "worst training envelope mismatch")
    for field, value in previous["certificate"].items():
        if field in worst:
            check(worst[field] == value, f"worst certificate mismatch: {field}")
    scalar_fields = ["host_offset_width_ns", "host_sampler_width_ns", "issuer_translation_width_ns",
                     "issuer_nvtx_width_ns", "gpu_resolution_ns", "pre_held_training_width_ns",
                     "training_abs_envelope_ns", "held_added_to_scalar_mixed_ns",
                     "host_gpu_error_ns", "isolation_error_ns", "conditional_host_gpu_error_ns",
                     "conditional_isolation_error_ns"]
    counts = {
        "endpoints": len(endpoints), "endpoint_timestamps": sum(r["timestamp_count"] for r in endpoints),
        "all_probes": len(constraints), "training_probes": sum(r["training_count"] for r in endpoints),
        "held_probes": len(held), "original_held_consistent": sum(r["original_consistency"] for r in held),
        "held_overlapping_both_training_intervals": sum(r["overlaps_both_training_intervals"] for r in held),
        "held_containing_both_training_intervals": sum(r["contains_both_training_intervals"] for r in held),
        "held_inside_both_training_intervals": sum(r["inside_both_training_intervals"] for r in held),
        "held_zero_slack": sum(r["slack_ns"] == [0, 0] for r in held),
        "held_containing_zero": sum(r["contains_zero"] for r in held),
        "endpoints_with_joint_zero_residual_witness": sum(r["all_marker_constant_residual_interval_ns"][0] <= 0 <=
                                                          r["all_marker_constant_residual_interval_ns"][1] for r in endpoints),
        "endpoints_with_projected_constant_minus_and_plus_2000_ns": sum(
            r["all_marker_constant_residual_interval_ns"][0] <= -2000 <= 2000 <=
            r["all_marker_constant_residual_interval_ns"][1] for r in endpoints),
        "endpoints_with_some_held_interval_inside_both_training_intervals": sum(
            r["held_inside_both_training_intervals"] > 0 for r in endpoints),
        "dominant_mixed_terms": dict(Counter(r["dominant_mixed_term"] for r in endpoints)),
        "mixed_winning_sides": dict(Counter(r["mixed_winning_side"] for r in endpoints)),
    }
    # These counts are arithmetic diagnostics only; no formal reader is called.
    for ceiling in (1000, 250000):
        counts[f"original_mixed_exceeds_{ceiling}_ns"] = sum(r["host_gpu_error_ns"] > ceiling for r in endpoints)
        counts[f"conditional_mixed_exceeds_{ceiling}_ns"] = sum(r["conditional_host_gpu_error_ns"] > ceiling for r in endpoints)
    distributions = {field: distribution([r[field] for r in endpoints]) for field in scalar_fields}
    distributions.update({f"held_slack_{side}_ns": distribution([r["held_slack_ns"][i] for r in endpoints])
                          for i, side in enumerate(("lower", "upper"))})
    distributions["held_interval_width_ns"] = distribution([r["width_ns"] for r in held])
    for key in ("all_marker_constant_residual_interval_ns", "held_only_constant_residual_interval_ns"):
        distributions[key.replace("interval", "width")] = distribution([r[key][1] - r[key][0] for r in endpoints])
    distributions["active_training_extreme_rate_allowance_ns"] = distribution(
        [r[f"training_extreme_{side}"][side]["rate_allowance_ns"] for r in endpoints for side in ("lower", "upper")])
    counterexample = next(r for r in held if (r["rank"], r["slot"], r["name"]) ==
                          (previous["rank"], previous["slot"], "held3"))
    candidate_values = [0, -25_000_000]
    check(all(counterexample["intersection_ns"][0] <= v <= counterexample["intersection_ns"][1]
              for v in candidate_values), "weak interval counterexample does not hold")
    check(not counterexample["training_at_start_ns"][0] <= candidate_values[1] <=
              counterexample["training_at_start_ns"][1], "large counterexample also fits training cone")
    summary = {
        "purpose": "conditional offline arithmetic diagnosis; not formal acceptance or hardware calibration",
        "python": sys.version, "platform": platform.platform(),
        "script": {"path": str(Path(__file__).resolve()), "sha256": digest(Path(__file__))},
        "clock_source": {"path": str(Path(sys.modules[ClockMap.__module__].__file__).resolve()),
                         "sha256": digest(Path(sys.modules[ClockMap.__module__].__file__)), "drift_ppm": DRIFT_PPM},
        "manifest": {"path": str(manifest_path), "sha256": digest(manifest_path), "entries": len(manifest)},
        "authenticated_inputs": identities, "counts": counts, "distributions": distributions,
        "worst_original_endpoint": worst,
        "worst_conditional_endpoint": max(endpoints, key=lambda r: r["conditional_host_gpu_error_ns"]),
        "weak_interval_counterexample": {"probe": counterexample, "possible_values_in_this_interval_ns": candidate_values,
            "limitation": "Both values fit this held interval alone; -25ms violates the training/drift cone. Neither is an observed residual."},
        "per_condition": {condition: {field: distribution([r[field] for r in endpoints if r["condition"] == condition])
                                      for field in ("host_gpu_error_ns", "conditional_host_gpu_error_ns", "held_added_to_scalar_mixed_ns")}
                          for condition in sorted({r["condition"] for r in endpoints})},
    }
    predicates = necessary_predicates(witness, identities["witness"]["sha256"])
    summary["necessary_predicates_summary"] = predicates["summary"]
    for name, value in (("clock_endpoints.json", endpoints), ("clock_held_constraints.json", held),
                        ("clock_summary.json", summary), ("clock_predicate_precision.json", predicates)):
        (out / name).write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps({"counts": counts, "distributions": distributions}, indent=2))


if __name__ == "__main__":
    main()
