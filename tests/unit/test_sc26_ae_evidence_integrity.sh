#!/usr/bin/env bash
# Verify the compact evidence archive and its manifest/marker hash closure.
set -euo pipefail

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
EVIDENCE_ROOT="${REPO_ROOT}/SC26-AE/evidence"

cd "${EVIDENCE_ROOT}"
sha256sum -c checksums.sha256 >/dev/null

python3 - "${EVIDENCE_ROOT}" <<'PY'
import hashlib
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
index = json.loads((root / "index.json").read_text(encoding="utf-8"))

def digest(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

for entry in index["artifacts"]:
    relative = entry["path"]
    if relative.startswith("/"):
        continue
    path = root / relative
    assert path.is_file(), relative
    assert entry["bytes"] == path.stat().st_size, relative
    assert entry["sha256"] == digest(path), relative

for model in ("gpt175b", "qwen3_a30b"):
    task_root = root / model / "task3_cpu_prebaked"
    manifest_path = task_root / "artifact_manifest.json"
    marker = json.loads((task_root / "run_marker.json").read_text(encoding="utf-8"))
    manifest_sha = digest(manifest_path)
    assert marker["manifest_sha256"] == manifest_sha, model
    assert marker["artifact_manifest_sha256"] == manifest_sha, model

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for file_entry in manifest["files"]:
        path = task_root / file_entry["path"]
        # Large runtime files remain external by design; compact copies are
        # checked whenever they are present in the branch.
        if not path.is_file():
            continue
        assert file_entry["size_bytes"] == path.stat().st_size, file_entry["path"]
        assert file_entry["sha256"] == digest(path), file_entry["path"]

print("EVIDENCE_HASH_CLOSURE=PASS")
print("EVIDENCE_MODEL_COUNT=2")
PY
