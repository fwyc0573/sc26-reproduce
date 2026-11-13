"""Test a source-derived NCCL ring chunk schedule against retained exact tree masks."""

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import permutations
import json
from pathlib import Path
import sys


def ring_tree(cycle, chunk):
    """Map the four ring contributions to the inspector's canonical addition tree."""
    order = [cycle[(chunk + offset) % len(cycle)] for offset in range(1, len(cycle) + 1)]
    pair = sorted(order[:2])
    return f"((({pair[0]}+{pair[1]})+{order[2]})+{order[3]})"


def inspect(ready, protocol, channels, chunk_elements, minimum_chunk_elements):
    import numpy as np

    if not ready.get("execution_completed") or ready["output_payload_count"] != ready["payload_count"]:
        raise ValueError("Chunk diagnosis requires every qualified native input and output")
    results = []
    for group in ready["groups"]:
        if len(group["members"]) != 4:
            continue
        record = group["candidate_masks"]
        path = Path(record["path"]).resolve()
        path.relative_to(Path("/mnt/codesign-exp/ycfeng"))
        if path.stat().st_size != record["bytes"]:
            raise ValueError("Candidate mask size differs from its report")
        mask = np.load(path, mmap_mode="r").reshape(-1)
        if mask.dtype != np.uint16 or mask.size != record["elements"]:
            raise ValueError("Candidate mask dtype or element count differs from its report")
        ranks = len(group["members"])
        allowed = np.full((ranks, channels), (1 << len(record["trees"])) - 1, dtype=np.uint16)
        loop_elements = ranks * channels * chunk_elements
        segment_count = 0
        covered_elements = 0
        for grid_offset in range(0, mask.size, loop_elements):
            divisor = ranks * channels * minimum_chunk_elements
            real_chunk_elements = min(chunk_elements,
                ((mask.size - grid_offset + divisor - 1) // divisor) * minimum_chunk_elements)
            for chunk in range(ranks):
                for channel in range(channels):
                    position = chunk * channels + channel if protocol == "LL" else channel * ranks + chunk
                    start = grid_offset + position * real_chunk_elements
                    stop = min(start + real_chunk_elements, mask.size)
                    if start >= stop:
                        continue
                    allowed[chunk, channel] &= np.bitwise_and.reduce(mask[start:stop])
                    segment_count += 1
                    covered_elements += stop - start
        if covered_elements != mask.size:
            raise ValueError("Proposed chunk schedule does not cover the actual buffer")
        cycles = [(0, *rest) for rest in permutations(range(1, ranks))]
        channel_results = []
        for channel in range(channels):
            supported = []
            for cycle in cycles:
                trees = [ring_tree(cycle, chunk) for chunk in range(ranks)]
                if all(int(allowed[chunk, channel]) & (1 << record["trees"].index(tree))
                       for chunk, tree in enumerate(trees)):
                    supported.append(list(cycle))
            channel_results.append({"channel": channel,
                "allowed_tree_masks": [int(allowed[chunk, channel]) for chunk in range(ranks)],
                "supported_ring_cycles": supported})
        result = {"case": group["case"], "step": group["step"], "ordinal": group["ordinal"],
            "members": group["members"], "elements": int(mask.size), "segments": segment_count,
            "zero_candidate_elements": group["zero_candidate_elements"], "channels": channel_results,
            "schedule_matches": all(row["supported_ring_cycles"] for row in channel_results),
            "schedule_unique": all(len(row["supported_ring_cycles"]) == 1 for row in channel_results)}
        results.append(result)
        print("QWEN_RING_CHUNK_HYPOTHESIS", result["members"], result["step"],
              "matches", result["schedule_matches"], "unique", result["schedule_unique"], flush=True)
    by_group = {}
    for result in results:
        by_group.setdefault(tuple(result["members"]), []).append(result)
    held_out = []
    for members, steps in by_group.items():
        steps.sort(key=lambda row: row["step"])
        reference = steps[0]
        comparisons = [{"step": row["step"], "cycles_equal": all(
            left["supported_ring_cycles"] == right["supported_ring_cycles"]
            for left, right in zip(reference["channels"], row["channels"]))}
            for row in steps[1:]]
        held_out.append({"members": list(members), "reference_step": reference["step"],
            "reference_unique": reference["schedule_unique"], "comparisons": comparisons})
    return {"scope": "Source-derived ring chunk hypothesis against actual masks; no fake result or timing acceptance.",
        "created_at": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "parameters": {"protocol": protocol, "channels": channels, "chunk_elements": chunk_elements,
                       "minimum_chunk_elements": minimum_chunk_elements},
        "groups": results, "held_out_steps": held_out,
        "all_schedules_match": bool(results) and all(row["schedule_matches"] for row in results),
        "all_schedules_unique": bool(results) and all(row["schedule_unique"] for row in results),
        "held_out_cycles_equal": bool(held_out) and all(row["comparisons"] and row["reference_unique"]
            and all(item["cycles_equal"] for item in row["comparisons"]) for row in held_out),
        "execution_completed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", choices=("LL", "SIMPLE"), required=True)
    parser.add_argument("--channels", type=int, required=True)
    parser.add_argument("--chunk-elements", type=int, required=True)
    parser.add_argument("--minimum-chunk-elements", type=int, required=True)
    options = parser.parse_args()
    if min(options.channels, options.chunk_elements, options.minimum_chunk_elements) <= 0:
        parser.error("channel and chunk parameters must be positive")
    report = inspect(json.loads(options.ready_report.read_text()), options.protocol, options.channels,
                     options.chunk_elements, options.minimum_chunk_elements)
    report["ready_sha256"] = hashlib.sha256(options.ready_report.read_bytes()).hexdigest()
    report["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
