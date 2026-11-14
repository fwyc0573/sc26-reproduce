"""Check the historical ring layout against one complete captured reduction group."""

import argparse
import hashlib
import json
from pathlib import Path

from inspect_qwen_reduction_chunks import inspect as inspect_chunks
from inspect_qwen_reduction_inputs import inspect as inspect_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-work-report", type=Path, required=True)
    parser.add_argument("--ring-schedule", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--ordinal", type=int, choices=(0,), required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    options = parser.parse_args()
    if min(options.rank, options.step, options.ordinal) < 0 or options.threads <= 0:
        parser.error("rank, step and ordinal must be nonnegative; threads must be positive")
    personal = Path("/mnt/codesign-exp/ycfeng")
    options.native_work_report.resolve().relative_to(personal)
    options.output_directory.resolve().relative_to(personal)
    native = json.loads(options.native_work_report.read_text())
    schedule = json.loads(options.ring_schedule.read_text())
    if not native["execution_completed"] or len(native["commands"]) != 1:
        raise ValueError("Channel diagnosis requires one complete native window")
    case = native["commands"][0]
    selected = next(row for row in case["ranks"] if row["rank"] == options.rank)
    source_manifest = Path(selected["reduction_collectives"][options.step]["manifest"])
    group = json.loads(source_manifest.read_text())["records"][options.ordinal]
    if len(group["members"]) != 4 or group["op"] != "SUM":
        raise ValueError("Channel diagnosis requires a four-member SUM buffer")
    options.output_directory.mkdir(exist_ok=False)
    masks = options.output_directory / "masks"
    masks.mkdir()
    ranks = []
    provenance = []
    for member in group["members"]:
        row = next(row for row in case["ranks"] if row["rank"] == member)
        original = Path(row["reduction_collectives"][options.step]["manifest"])
        original.resolve().relative_to(personal)
        raw = original.read_bytes()
        manifest = json.loads(raw)
        record = manifest["records"][options.ordinal]
        if (not manifest["completed"] or manifest["rank"] != member or manifest["step"] != options.step
                or any(record[key] != group[key] for key in ("step", "ordinal", "op", "members"))):
            raise ValueError("Selected native collective differs across peers")
        # These diagnostic manifests point at original tensors and retain their identities.
        # No operand or native output is copied or changed.
        directory = options.output_directory / f"rank{member}" / f"step{options.step}"
        directory.mkdir(parents=True)
        destination = directory / "collectives.json"
        destination.write_text(json.dumps(dict(manifest, records=[record]), indent=2) + "\n")
        ranks.append(dict(row, complete_steps=1, reduction_collectives=[
            {"step": options.step, "manifest": str(destination), "collective_count": 1}]))
        provenance.append({"rank": member, "source_manifest": str(original),
                           "source_manifest_sha256": hashlib.sha256(raw).hexdigest(),
                           "diagnostic_manifest": str(destination)})
    view = dict(native, scope="One-group arithmetic diagnosis, not a complete native workload qualification.",
                commands=[dict(case, ranks=ranks)])
    ready = inspect_inputs(view, options.threads, masks)
    ready["native_work_sha256"] = hashlib.sha256(options.native_work_report.read_bytes()).hexdigest()
    (options.output_directory / "operand_diagnosis.json").write_text(json.dumps(ready, indent=2) + "\n")
    parameters = schedule["parameters"]
    channels = inspect_chunks(ready, parameters["protocol"], parameters["channels"],
                              parameters["chunk_elements"], parameters["minimum_chunk_elements"])
    channels.update(scope="Historical fixed chunk layout versus one captured full buffer; diagnostic candidates only, no arithmetic selection or readiness publication.",
                    native_work_report=str(options.native_work_report), native_work_sha256=ready["native_work_sha256"],
                    schedule_sha256=hashlib.sha256(options.ring_schedule.read_bytes()).hexdigest(),
                    provenance=provenance, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (options.output_directory / "channel_diagnosis.json").write_text(json.dumps(channels, indent=2) + "\n")
    print("QWEN_FIXED_LAYOUT_DIAGNOSED", channels["all_schedules_match"], channels["all_schedules_unique"], flush=True)


if __name__ == "__main__":
    main()
