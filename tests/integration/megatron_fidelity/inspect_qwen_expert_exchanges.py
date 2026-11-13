"""Validate reconstructed TP1 EP2 forward and backward sends on actual native snapshots."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from inspect_qwen_expert_peer_values import expert_groups
from qwen_expert_replay import load_native_pair, native_exchanges, validate_native_exchanges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-source", type=Path, required=True)
    parser.add_argument("--native-audit-directory", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.native_audit_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    options.output.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    import torch

    audits = {rank: json.loads((options.native_audit_directory / ("rank" + str(rank) + ".json")).read_text())
              for rank in range(8)}
    groups, source_hash = expert_groups(options.native_source, audits[0]["arguments"])
    report = {"scope": "TP1 EP2 native send reconstruction only; no timing or optimizer state pass.",
              "python": sys.version, "torch": torch.__version__, "step": options.step,
              "rank_generator_sha256": source_hash, "expert_groups": groups, "boundaries": [],
              "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                                (Path(__file__), Path(__file__).with_name("qwen_expert_replay.py"))}}
    for members in groups:
        saved, experts = load_native_pair(audits, members, options.step)
        for key in sorted(saved[members[0]]):
            if key not in saved[members[1]]:
                raise ValueError("Native peer has a different layer/microbatch")
            rows = {rank: saved[rank][key] for rank in members}
            flows = native_exchanges(rows, members, {rank: experts[rank][key] for rank in members})
            checks = validate_native_exchanges(rows, flows)
            report["boundaries"].extend(dict(row, layer=key[0], microbatch=key[1]) for row in checks)
        del saved, experts
    report["passed"] = all(row[name] for row in report["boundaries"] for name in
                           ("dispatch_exact", "combine_exact", "combine_gradient_exact"))
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print("QWEN_NATIVE_EXCHANGE_ASSEMBLY", report["passed"], len(report["boundaries"]), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
