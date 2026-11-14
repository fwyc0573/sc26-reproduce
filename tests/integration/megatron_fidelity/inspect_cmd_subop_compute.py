"""Check recorded coarse computation and collective placement through the real parser."""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "megatron-sim-engine"))
from src.core import simu_engine
from src.core.static_graphs.parallel_group_manager import ParallelGroupManager
from src.core.static_graphs.rank_manager import RankManager


def inspect(capture):
    """Retain every measured CMD and reject compute outside its recorded parent."""
    if not capture.get("execution_completed"):
        raise ValueError("CMD capture is incomplete")
    args = {key: int(capture["arguments"][key]) for key in
            ("fake_gpus_per_node", "fake_world_size", "fake_pp", "fake_tp", "fake_exp")}
    groups = ParallelGroupManager(local_size=args["fake_gpus_per_node"],
                                  world_size=args["fake_world_size"], pp_size=args["fake_pp"],
                                  tp_size=args["fake_tp"], exp_size=args["fake_exp"])
    mpu = groups.get_mpu_info()
    ranks = RankManager(mpu, args["fake_gpus_per_node"], groups.get_all_groups()).get_rank_zoos()
    observations = []
    for sample in capture["samples"]:
        if not sample["measured"]:
            continue
        for line in sample["trace_records"]:
            _, rank, payload = line.split(":", 2)
            name, fields = simu_engine.parse_megatron_cmd(payload)
            if not fields.get("sub_operations") or fields["sub_operations"] == "[]":
                continue
            duration, end = float(fields["duration"]), float(fields["timestamp"])
            with patch.object(simu_engine, "get_comm_op_exc_time", return_value=0.0):
                children = simu_engine.extract_sub_operations(fields["sub_operations"],
                    end - duration, end, duration, int(rank), False, ranks[int(rank)])
            computation = sum(row.duration for row in children if row.op_kind == "comp")
            error = abs(computation - duration)
            observations.append({"ordinal": sample["ordinal"], "rank": int(rank), "name": name,
                "cmd_uid": fields["cmd_uid"], "parent_ms": duration, "children_compute_ms": computation,
                "absolute_error_ms": error,
                "relative_error_percent": error / duration * 100 if duration else None,
                "compute_conserved": error <= 0.010001,
                "children": [{"kind": row.op_kind, "name": row.name, "duration_ms": row.duration,
                              "compute_offset_ms": row.start_time - (end - duration),
                              "group": row.group_kind, "comm_func": row.comm_func,
                              "tensor_shape": row.tensor_shape, "tensor_dtype": str(row.tensor_dtype)}
                             for row in children]})
    if not observations:
        raise ValueError("CMD capture contains no measured communication suboperations")
    return {"execution_completed": True, "python": sys.version, "observations": observations,
            "compute_conserved": all(row["compute_conserved"] for row in observations),
            "scope": "Real fake-profile parser; communication estimator returns zero solely to inspect recorded computation. A pass qualifies conservation, not native timing accuracy."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    with redirect_stdout(io.StringIO()):
        report = inspect(json.loads(options.capture.read_text()))
    report["capture"] = str(options.capture)
    report["capture_sha256"] = hashlib.sha256(options.capture.read_bytes()).hexdigest()
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print("CMD_SUBOP_COMPUTE_CONSERVED", report["compute_conserved"], len(report["observations"]), flush=True)
    return 0 if report["compute_conserved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
