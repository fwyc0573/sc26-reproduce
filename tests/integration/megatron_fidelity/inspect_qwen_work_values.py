"""Inspect retained fake MoE tensor identities without running another GPU job."""

import argparse
from functools import lru_cache
import hashlib
import json
from math import prod
from pathlib import Path
import sys


DTYPE_BYTES = {"torch.bfloat16": 2, "torch.float32": 4}


@lru_cache(maxsize=None)
def zero_digest(shape, dtype):
    """Hash the canonical positive-zero storage for an observed tensor layout."""
    remaining = prod(shape) * DTYPE_BYTES[dtype]
    digest = hashlib.sha256()
    block = bytes(1024 * 1024)
    while remaining:
        size = min(remaining, len(block))
        digest.update(block[:size])
        remaining -= size
    return digest.hexdigest()


def has_zero_identity(tensor):
    return tensor["sha256"] == zero_digest(tuple(tensor["shape"]), tensor["dtype"])


def inspect(capture):
    ranks = []
    for command in capture["commands"]:
        audit = command["audit"]
        steps = []
        for ordinal, step in enumerate(audit["steps"]):
            moe = step["moe"]
            expert_gradients = [value for value in step["grads_before_optimizer"]
                                if ".mlp.experts." in value["name"]]
            if not moe or not expert_gradients:
                raise ValueError("The retained step is missing MoE or expert gradient identities")
            steps.append({
                "ordinal": ordinal,
                "measured": ordinal >= capture["warmup_steps"],
                "moe_records": len(moe),
                "nonzero_input_identities": sum(not has_zero_identity(row["input"]) for row in moe),
                "zero_dispatched_input_identities": sum(has_zero_identity(row["dispatched_input"]) for row in moe),
                "zero_expert_output_identities": sum(has_zero_identity(row["expert_output"]) for row in moe),
                "zero_moe_output_identities": sum(has_zero_identity(row["output"]) for row in moe),
                "dispatched_layouts": sorted({(tuple(row["dispatched_input"]["shape"]),
                                               row["dispatched_input"]["dtype"]) for row in moe}),
                "expert_gradient_count": len(expert_gradients),
                "zero_expert_gradient_identities": sum(has_zero_identity(row) for row in expert_gradients),
                "optimizer_update_successful": step["optimizer"]["update_successful"],
            })
        ranks.append({"case": command["case"], "rank": command["rank"], "steps": steps})
    return {"scope": "Observed fake MoE values and gradients; native identity and timing remain unverified.",
            "warmup_steps": capture["warmup_steps"], "measured_steps": capture["measured_steps"],
            "ranks": ranks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    report = inspect(json.loads(options.capture.read_text()))
    report["capture"] = str(options.capture.resolve())
    report["capture_sha256"] = hashlib.sha256(options.capture.read_bytes()).hexdigest()
    report["query_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["python"] = sys.version
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    for rank in report["ranks"]:
        print("rank", rank["rank"], "steps", len(rank["steps"]),
              "zero_dispatched_inputs", sum(row["zero_dispatched_input_identities"] for row in rank["steps"]),
              "zero_expert_gradients", sum(row["zero_expert_gradient_identities"] for row in rank["steps"]))


if __name__ == "__main__":
    main()
