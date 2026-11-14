"""Prepare independent Dense replay inputs with native-exact shared initial weights."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from audit_old_dense_work import tensor_identity


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(prepared, publication, embedding_cache, output_directory):
    """Reuse published pipeline tensors and qualify initial weights before GPU allocation."""
    import torch

    if not (publication["existing_inputs_qualified"] and publication["execution_completed"]):
        raise ValueError("Dense native publication is not qualified")
    personal = Path("/mnt/codesign-exp/ycfeng")
    embedding_cache.resolve().relative_to(personal)
    output_directory.resolve().relative_to(personal)
    native = Path(publication["native_inputs"])
    if native != Path(prepared["native_replay_source"]):
        raise ValueError("Dense command plan uses a different native publication")
    audits = {}
    for row in publication["metadata"]["native_audits"]:
        path = native / "native_audit" / ("rank" + str(row["rank"]) + ".json")
        if file_sha256(path) != row["sha256"]:
            raise ValueError("Published native audit changed")
        audits[row["rank"]] = json.loads(path.read_text())
    output_directory.mkdir(parents=True, exist_ok=False)
    pipeline = output_directory / "native_pipeline_replay"
    pipeline.mkdir()
    sources = native / "native_pipeline_replay"
    links = []
    for row in publication["metadata"]["pipeline"]:
        source = sources / Path(row["path"]).name
        if source.stat().st_size != row["bytes"]:
            raise ValueError("Published pipeline payload size changed")
        target = pipeline / source.name
        target.symlink_to(os.path.relpath(source, target.parent))
        links.append({"path": str(target), "source": str(source), "bytes": row["bytes"],
                      "link": os.readlink(target)})
    if {path.name for path in sources.iterdir()} != {Path(row["path"]).name for row in links}:
        raise ValueError("Published pipeline directory has unexpected files")
    shared = []
    for rank, audit in audits.items():
        weights = audit["shared_weights"]
        if len(weights) != 1:
            raise ValueError("Dense audit must identify one shared embedding weight")
        expected = weights[0]
        if not expected["pre_process"]:
            continue
        source = embedding_cache / ("shared_embedding_from_rank" + str(rank) + ".pt")
        before = source.stat()
        source_digest = file_sha256(source)
        weight = torch.load(source, map_location="cpu")
        source_identity = tensor_identity(weight)
        # Native shared-embedding reduction resolves signed zeros to positive zero.
        # Reuse the audit's zero normalization and require exact native storage below.
        negative_zeros = int(((weight == 0) & torch.signbit(weight)).sum())
        weight[weight == 0] = 0
        identity = tensor_identity(weight)
        if identity["shape"] != expected["shape"] or identity["sha256"] != expected["sha256"]:
            raise ValueError("Cached initial shared weight differs from native")
        params = [row for row in audit["parameter_shapes"]
                  if row["sha256"] == expected["sha256"] and row["shape"] == expected["shape"]]
        if len(params) != 1 or identity["raw_sha256"] != params[0]["raw_sha256"]:
            raise ValueError("Cached shared weight storage differs from native")
        for peer in audits.values():
            if peer["shared_weights"][0]["sha256"] != identity["sha256"]:
                raise ValueError("Native ranks disagree on shared initial weights")
        target = pipeline / source.name
        with target.open("xb") as output:
            torch.save(weight, output)
        digest = file_sha256(target)
        if (file_sha256(source) != source_digest
                or source.stat().st_mtime_ns != before.st_mtime_ns):
            raise ValueError("Initial shared weight changed during publication")
        status = target.stat()
        shared.append({"first_pipeline_rank": rank, "source": str(source), "path": str(target),
                       "bytes": status.st_size, "mtime_ns": status.st_mtime_ns,
                       "file_sha256": digest, "tensor_identity": identity,
                       "source_file_sha256": source_digest,
                       "source_tensor_identity": source_identity,
                       "negative_zeros_normalized": negative_zeros})
        del weight
    first_stages = {rank for rank, audit in audits.items()
                    if audit["shared_weights"][0]["pre_process"]}
    if {row["first_pipeline_rank"] for row in shared} != first_stages:
        raise ValueError("Dense publication is missing first-stage initial weights")
    commands = json.loads(json.dumps(prepared))
    for row in commands["commands"]:
        command = row["command"]
        position = command.index("--native-replay-directory") + 1
        if Path(command[position]) != sources:
            raise ValueError("Dense command has a different pipeline replay source")
        command[position] = str(pipeline)
    commands["shared_initial_weights_qualified"] = True
    commands["pipeline_replay_directory"] = str(pipeline)
    return {"execution_completed": True, "passed": True, "python": sys.version,
            "scope": "CPU qualification of native-exact initial shared weights and independent replay caches; GPU timing remains pending.",
            "prepared": commands, "shared_initial_weights": shared, "pipeline_links": links}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-report", type=Path, required=True)
    parser.add_argument("--native-publication", type=Path, required=True)
    parser.add_argument("--embedding-cache-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--prepared-output", type=Path, required=True)
    options = parser.parse_args()
    report = prepare(json.loads(options.prepared_report.read_text()),
                     json.loads(options.native_publication.read_text()),
                     options.embedding_cache_directory, options.output_directory)
    for path, value in ((options.prepared_output, report["prepared"]),
                        (options.local_report, report),
                        (options.output_directory / "READY.json", report)):
        with path.open("x") as output:
            output.write(json.dumps(value, indent=2) + "\n")
    print("DENSE_PARTITION_INPUTS_READY", len(report["shared_initial_weights"]),
          len(report["pipeline_links"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
