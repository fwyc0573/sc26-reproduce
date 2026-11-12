"""Run pending baseline regressions and inspect the installed Nsight export schema."""

import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
import sys


TESTS = (
    "tests/unit_tests/profiler/test_cmd_trace_controls.py",
    "tests/unit_tests/distributed/test_ddp_overlap_trace.py",
    "tests/unit_tests/distributed/test_ddp_overlap_trace_scaling.py",
    "tests/unit_tests/test_training_scaling_ddp_overlap_finalize_base.py",
    "tests/unit_tests/test_training_optimizer_microphase.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--matrix-size", type=int, required=True)
    parser.add_argument("--launches", type=int, required=True)
    parser.add_argument("--sleep-cycles", type=int, required=True)
    args = parser.parse_args()
    cloud = args.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    cloud.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[3]
    report = {"python": sys.version, "executable": sys.executable, "commands": []}

    def run(command, log_name):
        with (cloud / log_name).open("w") as output:
            result = subprocess.run(command, cwd=root, stdout=output, stderr=subprocess.STDOUT)
        report["commands"].append({"command": command, "returncode": result.returncode, "log": str(cloud / log_name)})
        return result.returncode

    tests_status = run([sys.executable, "-m", "pytest", "-q", *TESTS], "regressions.log")
    profile = cloud / "oracle"
    workload_status = run([
        "nsys", "profile", "--force-overwrite=false", "--trace=cuda,nvtx", "--sample=none",
        "--cpuctxsw=none", "--output=" + str(profile),
        sys.executable, str(root / "tests/integration/megatron_fidelity/nsys_oracle_probe.py"),
        "--matrix-size", str(args.matrix_size), "--launches", str(args.launches),
        "--sleep-cycles", str(args.sleep_cycles), "--output", str(cloud / "workload.json"),
    ], "profile.log")
    if workload_status == 0:
        export_status = run([
            "nsys", "export", "--type=sqlite", "--output=" + str(profile.with_suffix(".sqlite")),
            str(profile.with_suffix(".nsys-rep")),
        ], "export.log")
        if export_status == 0:
            with sqlite3.connect("file:" + str(profile.with_suffix(".sqlite")) + "?mode=ro", uri=True) as conn:
                tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
                report["schema"] = {}
                for table in ("NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_KERNEL", "StringIds"):
                    assert table in tables, (table, tables)
                    cursor = conn.execute('SELECT * FROM "' + table + '"')
                    rows = cursor.fetchall()
                    projection = {"columns": [item[0] for item in cursor.description], "rows": rows}
                    (cloud / (table + ".json")).write_text(json.dumps(projection) + "\n")
                    report["schema"][table] = {"columns": projection["columns"], "count": len(rows), "projection": str(cloud / (table + ".json"))}
                report["sqlite"] = str(profile.with_suffix(".sqlite"))
            report["workload"] = json.loads((cloud / "workload.json").read_text())
    report["regressions_pass"] = tests_status == 0
    report["nsys_export_pass"] = "schema" in report
    for path in (args.local_report, cloud / "qualification.json"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print("BASELINE_QUALIFICATION_PASS" if report["regressions_pass"] and report["nsys_export_pass"] else "BASELINE_QUALIFICATION_FAIL", flush=True)
    return 0 if report["regressions_pass"] and report["nsys_export_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
