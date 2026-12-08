"""CPU qualify registered frozen arguments using the existing native prepare-only entry."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from target_timing_cases import CASES, get_case, training_arguments
import target_dense_timing_matrix as timing


TARGET_COMMIT = "685fb8bd970185e9ac3283fe32a5d6667bf4b268"
DENSE_ARGUMENT_SOURCE = timing.ORIGINAL / "target_native_cpu_ready_1115bw.json"


def native_arguments(case):
    """Keep the unnamed Dense capture's released argv and explicit loss scale."""
    case = get_case(case)
    if case.name != "dense":
        return training_arguments(case, None)
    ready = json.loads(DENSE_ARGUMENT_SOURCE.read_text())
    timing.require(case.configuration is None and ready["execution_completed"]
        and ready["rank"] == 0 and Path(ready["target_source"]).resolve() == timing.TARGET
        and ready["microbatches"] == case.microbatches,
        "Original Dense CPU arguments are incomplete or belong to another target")
    return [*ready["arguments"], "--initial-loss-scale", "128"]


def prepared_rank_matches(case, rank, row, arguments):
    if not (row["execution_completed"] and row["rank"] == rank and row["arguments"] == arguments
            and row["microbatches"] == case.microbatches):
        return False
    if case.name == "dense":
        evaluation = case.global_batch * int(arguments[arguments.index("--eval-iters") + 1])
        expected = [("train", case.global_batch * case.steps), ("valid", evaluation), ("test", evaluation)]
        return (row.get("target_source") == str(timing.TARGET)
            and row.get("timing_mode") == "off" and row.get("warmup_steps") == 5
            and row.get("helper_calls_exact") == 2 and row.get("layer_norm") == "FusedLayerNorm"
            and [(item["split"], item["samples_checked"]) for item in row["datasets"]] == expected
            and all(item["available_samples"] >= item["samples_checked"] for item in row["datasets"]))
    if case.overlap_grad_reduce:
        return row["overlap_configuration"] == {
            "world_size": case.world, "tp": case.tp, "pp": case.pp, "ep": case.ep,
            "global_batch_size": case.global_batch, "overlap_grad_reduce": True,
            "ddp_bucket_size": case.bucket_size}
    if not case.dense_te:
        raise ValueError(f"No CPU configuration check for {case.name}")
    from probe_target_model_constructors import expected_control
    return row.get("case") == case.name and row.get("resolved_configuration") == expected_control(case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--target-source", type=Path, default=timing.TARGET)
    parser.add_argument("--temporary-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recording-marker", help="Bind full argument readback to this two-step measurement")
    options = parser.parse_args()
    case = get_case(options.case)
    timing.require(case.name == "dense" or case.configuration is not None, "CPU qualification requires frozen arguments")
    window = case.operand_window(2, recording_marker=options.recording_marker) if options.recording_marker is not None else case
    argument_source = DENSE_ARGUMENT_SOURCE if case.name == "dense" else case.configuration
    configuration = json.loads(argument_source.read_text())
    arguments = native_arguments(case)
    options.temporary_directory.mkdir(parents=True, exist_ok=False)
    prepared_ranks = []
    for rank in range(case.world):
        prepared_dir = options.temporary_directory / f"rank{rank}" / "prepared"
        command = [timing.PYTHON, "-B", str(Path(__file__).with_name("capture_target_native.py")),
            "--target-source", str(options.target_source), "--output-directory", str(prepared_dir),
            "--warmup-steps", "5", "--timing-mode", "off", "--prepare-only",
            "--device-capability", "9", "0", *(["--case", case.name] if case.dense_te else []),
            *(["--prepare-cache-directory", str(options.temporary_directory.resolve() / "cache")]
              if case.dense_te or case.name == "dense" else []), *arguments]
        environment = dict(os.environ, RANK=str(rank), WORLD_SIZE=str(case.world), LOCAL_RANK="0")
        environment.update(case.worker_environment)
        if case.name == "dense":
            environment["CUDA_VISIBLE_DEVICES"] = ""
        completed = subprocess.run(command, cwd=options.target_source if case.name == "dense" else timing.ROOT, env=environment,
                                   text=True, capture_output=True)
        if completed.returncode:
            raise RuntimeError(completed.stdout + completed.stderr)
        prepared = json.loads((prepared_dir / "prepared.json").read_text())
        timing.require(prepared_rank_matches(case, rank, prepared, arguments),
                       "Pinned target prepare-only admission differs from the registered rank/configuration")
        timing.require(all(timing.verify_hashes(prepared["source_sha256"]).values()),
                       "Native CPU admission sources changed")
        prepared_ranks.append(prepared)
    output = {**window.recording_identity, "case": case.name, "passed": True, "execution_completed": True,
        "target_source": str(options.target_source.resolve()), "target_commit": TARGET_COMMIT if case.name == "dense" else configuration["target_commit"],
        "python": prepared_ranks[0]["python"], "torch": prepared_ranks[0]["torch"],
        "world_size": case.world, "native_deterministic_backward": case.deterministic_backward,
        "bucket_size": case.bucket_size,
        "arguments": arguments, "prepared_ranks": prepared_ranks,
        "cases": [{"case": case.name, "world_size": case.world, "arguments": arguments,
                   "ranks": [{"rank": rank, "microbatches": case.microbatches} for rank in range(case.world)]
                   }],
        "source_sha256": {str(Path(__file__).resolve()): timing.sha256(Path(__file__)),
            str(timing.ROOT / "tests/integration/megatron_fidelity/capture_target_native.py"): timing.sha256(
                timing.ROOT / "tests/integration/megatron_fidelity/capture_target_native.py"),
            str(argument_source.resolve()): timing.sha256(argument_source)}}
    if case.overlap_grad_reduce:
        output.update(bucket_selection_evidence=configuration["bucket_selection_evidence"],
                      layout_status=configuration.get("layout_status", "native operand capture required"))
    for prepared in prepared_ranks:
        output["source_sha256"].update(prepared["source_sha256"])
    output["source_sha256"].update({str(path): timing.sha256(path) for path in
        options.target_source.resolve().rglob("*.py")})
    registry = Path(__file__).with_name("target_timing_cases.py").resolve()
    output["source_sha256"][str(registry)] = timing.sha256(registry)
    timing.require(all(timing.verify_hashes(output["source_sha256"]).values()), "CPU admission sources changed")
    timing.write_json(options.output, output, exclusive=True)
    print("TARGET_OVERLAP_ARGUMENTS_CPU_PASS", case.name, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
