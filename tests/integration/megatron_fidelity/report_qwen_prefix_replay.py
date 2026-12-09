"""Compare rank-one D1 completion queries and wall times with the pre-run forecast."""

import argparse
import json
from pathlib import Path
import shlex
import sqlite3
from statistics import median
import subprocess

from report_qwen_capture_runtime import (
    measure_profile,
    observe_completions,
    read,
    sha256,
)
from report_qwen_capture_wall import REMOTE
from target_timing_admission import canonical_sha256


def command_key(label):
    # CMD assigns a new UUID to each invocation; retain it in the output, not the join key.
    key, suffix = label.rsplit("|cmd_uid=", 1)
    assert suffix.startswith("cmd-") and len(suffix) == 16
    return key


def compare_step(forecast, base, timed, walls):
    ordinal = forecast["ordinal"]
    assert base["ordinal"] == timed["ordinal"] == ordinal
    comparisons = []
    for expected, actual in zip(forecast["commands"], timed["completion"], strict=True):
        key = command_key(expected["command"])
        assert key == command_key(actual["command"]), (ordinal, key, actual["command"])
        predicted, observed = expected["query_count"], actual["observed_query_burst"]
        comparisons.append(
            dict(
                command=actual["command"],
                forecast_command=expected["command"],
                predicted=predicted,
                observed=observed,
                error=observed - predicted,
            )
        )
    predicted = sum(c["predicted"] for c in comparisons)
    assert predicted == forecast["expected_queries"] and len(comparisons) == 28
    observed = sum(c["observed"] for c in comparisons)
    delta = {
        k: timed["api_ns"].get(k, 0) - base["api_ns"].get(k, 0)
        for k in ("event_query", "event_lifecycle", "synchronize", "other_runtime")
    }
    outside = timed["outside_recorded_runtime_ns"] - base["outside_recorded_runtime_ns"]
    assert sum(delta.values()) + outside == timed["scope_ns"] - base["scope_ns"]
    return dict(
        ordinal=ordinal,
        predicted_queries=predicted,
        observed_completion_queries=observed,
        observed_minus_predicted_queries=observed - predicted,
        absolute_query_error=abs(observed - predicted),
        relative_query_error=None
        if observed == 0
        else abs(predicted - observed) / observed,
        commands=comparisons,
        prior_queries=forecast["prior_queries"],
        main_thread_event_query_delta=timed["counts"].get("event_query", 0)
        - base["counts"].get("event_query", 0),
        runtime_api_delta_ns=delta,
        outside_recorded_runtime_delta_ns=outside,
        prior_outside_recorded_runtime_delta_ns=forecast[
            "prior_outside_recorded_runtime_delta_ns"
        ],
        wall_ms=walls,
        prior_wall_ms=forecast["prior_wall_ms"],
        on_minus_off_ms=walls["on"] - walls["off"],
        on_nvtx_minus_nvtx_ms=walls["on_nvtx"] - walls["nvtx"],
    )


def compare(directory, predictions, native_reference):
    plan = read(directory / "plan.json")
    task = Path(plan["receipt_path"]).parent
    frozen = read(predictions)
    case = plan["case"]
    expected = frozen["cases"][case]
    assert (plan["rank"], plan["unit"], frozen["rank"], frozen["repetition"]) == (
        1,
        "rep0",
        1,
        0,
    )
    assert canonical_sha256(plan) == expected["rep0_plan"] and plan == read(
        Path(plan["plan_path"])
    )
    assert sha256(Path(frozen["basis"])) == frozen["basis_sha256"]
    proof_path = Path(plan["plan_path"].removesuffix("_plan.json") + "_verified.json")
    proof = read(proof_path)
    owner = read(Path(plan["receipt_path"]))
    assert (
        proof["case"] == case
        and proof["passed"]
        and proof["phase"] == owner["terminal"]["phase"] == "Succeeded"
    )
    assert (
        proof["uid"] == owner["uid"] != expected["historical_rep0_uid"]
        and proof["plan_sha256"] == expected["rep0_plan"]
        and owner["matrix_sha256"] == sha256(Path(plan["plan_path"]))
        and owner["freeze_released"]
    )
    native = read(native_reference)
    assert native["case"] == case and native["plan"] == expected["native_plan"]
    nref = native["reference"]["native_timing_reference"]
    assert all(
        Path(nref[k]).parent == task and sha256(Path(nref[k])) == v
        for k, v in native["receipt_sha256"].items()
    )
    assert read(Path(nref["submission"]))["uid"] == native["uid"]
    identity = plan["configuration_matching"]
    assert (
        identity["qualification_sha256"]
        == sha256(Path(plan["qualification_report"]))
        == native["reference"]["qualification_sha256"]
        and identity["qualification_job_uid"]
        == native["reference"]["qualification_job_uid"]
    )
    (entry,) = {
        Path(row["command"][row["command"].index("--target-source") - 1])
        for row in plan["commands"]
    }
    assert (
        entry.name == "target_qwen_fake_work.py"
        and sha256(entry) == plan["source_sha256"][str(entry)]
    )
    cmd = entry.parents[3] / "megatron/profiler/cmd.py"
    # The operand report lists its reconstruction scripts. The released owner
    # records the full source inventory used by the qualification job.
    original = identity["original_qualification_owner"]
    path = Path(original["path"])
    assert sha256(path) == original["sha256"] == plan["source_sha256"][str(path)]
    qualification = read(path)
    assert qualification["source_release_evidence"]["uid"] == identity["qualification_job_uid"]
    assert qualification["qualification_sha256"] == identity["qualification_sha256"]
    hist = {
        k: v
        for k, v in qualification["source_sha256"].items()
        if k.endswith("/megatron/profiler/cmd.py")
    }
    assert len(hist) == 1 and str(cmd) not in hist
    pins = {
        k: v
        for k, v in plan["source_sha256"].items()
        if k.endswith("/megatron/profiler/cmd.py")
    }
    assert (
        pins == hist | {str(cmd): frozen["cmd_sha256"]}
        and sha256(cmd)
        == frozen["cmd_sha256"]
        == native["reference"]["native_capture_sha256"]["cmd.py"]
    )
    modes = ["on", "off", "nvtx", "on_nvtx"]
    assert [r["mode"] for r in plan["commands"]] == modes
    requests = {}
    for row in plan["commands"]:
        mode = row["mode"]
        facts = proof["artifacts"][mode]
        assert facts["rank_business"]["path"] == row["rank_business"]
        requests[mode] = dict(mode=mode, case=case, **facts["rank_business"])
    originals = json.loads(
        subprocess.check_output(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                "shai-ycfeng",
                shlex.join(["python3", "-c", REMOTE]),
            ],
            input=json.dumps(
                {
                    k: dict(v, entry=str(entry), entry_sha256=sha256(entry))
                    for k, v in requests.items()
                }
            ).encode(),
            timeout=60,
        )
    )
    assert set(originals) == set(modes)
    for v in originals.values():
        assert (
            v["training_arguments"] == identity["training_arguments"]
            and v["deterministic_backward"] == identity["timing_deterministic_backward"]
            and [s["ordinal"] for s in v["samples"]] == list(range(5, 15))
        )
        assert [
            (s["forward"], s["backward"], s["optimizer"]) for s in v["samples"]
        ] == [
            (s["forward"], s["backward"], s["optimizer"])
            for s in originals["on"]["samples"]
        ]
    profiles = {}
    for mode in ("nvtx", "on_nvtx"):
        fact = proof["artifacts"][mode]["profile"]
        db = directory / (mode + ".sqlite")
        raw = directory / (mode + ".nsys-rep")
        export = read(directory / (mode + ".export.json"))
        (row,) = (r for r in plan["commands"] if r["mode"] == mode)
        assert (
            fact["path"] == row["profile"]
            and raw.stat().st_size == fact["bytes"]
            and sha256(raw) == fact["sha256"] == export["profile_sha256"]
            and sha256(db) == export["sqlite_sha256"]
        )
        with sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True) as con:
            (uuid,) = set(
                v[0]
                for v in con.execute(
                    "SELECT g.uuid FROM TARGET_INFO_GPU g JOIN (SELECT DISTINCT deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL) k ON g.id=k.deviceId"
                )
            )
        assert uuid.lower().removeprefix("gpu-") == proof["placement"][
            "uuid"
        ].lower().removeprefix("gpu-")
        profiles[mode] = dict(
            **measure_profile(
                db, mode, originals[mode]["samples"], observe_completions
            ),
            profile=fact,
            sqlite_sha256=export["sqlite_sha256"],
            uuid=uuid,
        )
    rows = []
    for i, (step, base, timed) in enumerate(
        zip(
            expected["steps"],
            profiles["nvtx"]["steps"],
            profiles["on_nvtx"]["steps"],
            strict=True,
        )
    ):
        assert step["ordinal"] == 5 + i
        rows.append(
            compare_step(
                step,
                base,
                timed,
                {m: originals[m]["samples"][i]["wall_ms"] for m in modes},
            )
        )
    return dict(
        case=case,
        uid=proof["uid"],
        native_uid=native["uid"],
        verification_sha256=sha256(proof_path),
        forecast_sha256=sha256(predictions),
        plan=expected["rep0_plan"],
        cmd_sha256=pins,
        profiles=profiles,
        wall_originals=requests,
        steps=rows,
        median={
            k: median(s[k] for s in rows)
            for k in (
                "observed_completion_queries",
                "observed_minus_predicted_queries",
                "outside_recorded_runtime_delta_ns",
                "on_minus_off_ms",
                "on_nvtx_minus_nvtx_ms",
            )
        },
        formal_accuracy_passed=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "predictions", "native_reference"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.directory, args.predictions, args.native_reference),
            allow_nan=False,
        )
    )
