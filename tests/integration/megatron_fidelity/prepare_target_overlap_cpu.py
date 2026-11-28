"""CPU qualify registered frozen arguments using the existing native prepare-only entry."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from target_timing_cases import CASES, get_case, training_arguments
import target_dense_timing_matrix as timing


def prepared_rank_matches(case, rank, row, arguments):
    if not (row["execution_completed"] and row["rank"] == rank and row["arguments"] == arguments
            and row["microbatches"] == case.microbatches):
        return False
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
    timing.require(case.configuration is not None, "CPU qualification requires frozen arguments")
    window = case.operand_window(2, recording_marker=options.recording_marker) if options.recording_marker is not None else case
    configuration = json.loads(case.configuration.read_text())
    arguments = training_arguments(case, None)
    options.temporary_directory.mkdir(parents=True, exist_ok=False)
    prepared_ranks = []
    for rank in range(case.world):
        prepared_dir = options.temporary_directory / f"rank{rank}" / "prepared"
        command = [timing.PYTHON, "-B", str(Path(__file__).with_name("capture_target_native.py")),
            "--target-source", str(options.target_source), "--output-directory", str(prepared_dir),
            "--warmup-steps", "5", "--timing-mode", "off", "--prepare-only",
            "--device-capability", "9", "0", *(["--case", case.name,
                "--prepare-cache-directory", str(options.temporary_directory.resolve() / "cache")] if case.dense_te else []), *arguments]
        environment = dict(os.environ, RANK=str(rank), WORLD_SIZE=str(case.world), LOCAL_RANK="0")
        environment.update(case.worker_environment)
        completed = subprocess.run(command, cwd=timing.ROOT, env=environment,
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
        "target_source": str(options.target_source.resolve()), "target_commit": configuration["target_commit"],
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
            str(case.configuration.resolve()): timing.sha256(case.configuration)}}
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
