"""Qualify the two actual native TP2 embedding operands before a fake replay."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from audit_old_dense_work import tensor_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--native-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    import torch

    configuration = json.loads(options.configuration.read_text())
    dimensions = configuration["dimensions"]
    if dimensions["tp"] != 2:
        raise ValueError("This qualification covers the captured two-member embedding SUM")
    root = options.native_directory.resolve()
    profiles = ["lower_vocab", "both_vocab_shards"]
    report = {"scope": "Actual native embedding operands and input-only CPU reconstruction; no CUDA or timing pass.",
              "python": sys.version, "torch": torch.__version__,
              "configuration_sha256": hashlib.sha256(options.configuration.read_bytes()).hexdigest(),
              "native_directory": None, "files": {}, "ranks": [], "comparisons": []}
    audits, manifests, inputs = [], [], []
    for rank in range(dimensions["tp"]):
        audit_name = "native_rank" + str(rank) + ".json"
        manifest_name = "operands/rank" + str(rank) + "/step0/collectives.json"
        audit = json.loads((root / audit_name).read_text())
        manifest = json.loads((root / manifest_name).read_text())
        if (audit["mode"] != "native" or audit["rank"] != rank
                or [row["name"] for row in audit["profiles"]] != profiles
                or not manifest["completed"] or manifest["rank"] != rank or manifest["step"] != 0
                or len(manifest["records"]) != len(profiles)):
            raise ValueError("Native rank, profiles or complete collective count differ")
        expected_weight_shape = [dimensions["vocab"] // dimensions["tp"], dimensions["hidden"]]
        if audit["weight_identity"]["shape"] != expected_weight_shape:
            raise ValueError("Native initialized weight layout differs from the configuration")
        for name in (audit_name, manifest_name):
            report["files"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
        values = []
        for ordinal, row in enumerate(manifest["records"]):
            name = "operands/rank" + str(rank) + "/step0/collective" + str(ordinal) + ".pt"
            source = Path(row["path"])
            native_directory = source.parents[3]
            native_directory.relative_to(Path("/mnt/codesign-exp/ycfeng"))
            if report["native_directory"] is None:
                report["native_directory"] = str(native_directory)
            if str(native_directory) != report["native_directory"] or source != native_directory / name:
                raise ValueError("Native operand path differs from the selected rank and ordinal")
            blob = torch.load(root / name, map_location="cpu", weights_only=True)
            for key, expected in (("rank", rank), ("step", 0), ("ordinal", ordinal),
                                  ("op", "SUM"), ("members", [0, 1])):
                if row[key] != expected or blob[key] != expected:
                    raise ValueError("Native operand identity differs: " + key)
            value = blob["input"]
            if (list(value.shape) != [dimensions["micro_batch_size"], dimensions["sequence"], dimensions["hidden"]]
                    or value.dtype != torch.bfloat16 or tensor_identity(value) != row["input_identity"]
                    or (root / name).stat().st_size != row["bytes"]):
                raise ValueError("Native input tensor differs from its recorded identity")
            report["files"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
            values.append(value)
        audits.append(audit)
        manifests.append(manifest)
        inputs.append(values)
        report["ranks"].append({"rank": rank, "profiles": profiles, "collectives": len(values),
                                "weight_identity": audit["weight_identity"]})
    for ordinal, name in enumerate(profiles):
        if audits[0]["profiles"][ordinal]["input_identity"] != audits[1]["profiles"][ordinal]["input_identity"]:
            raise ValueError("Native TP ranks received different input tokens")
        combined = tensor_identity(inputs[0][ordinal] + inputs[1][ordinal])
        for rank in range(dimensions["tp"]):
            expected = audits[rank]["profiles"][ordinal]["output_identity"]
            exact = combined == expected == manifests[rank]["records"][ordinal]["output_identity"]
            report["comparisons"].append({"rank": rank, "profile": name, "output_exact": exact})
            if not exact:
                raise ValueError("Input-only SUM differs from the actual native embedding output")
    report["passed"] = True
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print("QWEN_TP_EMBEDDING_NATIVE_OPERANDS", len(report["comparisons"]), "PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
