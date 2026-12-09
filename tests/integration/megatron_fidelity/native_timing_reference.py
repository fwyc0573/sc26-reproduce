"""Consume native timing receipts against the sources in their producing checkout."""

import json
from pathlib import Path


def require_current_execution_source_closure(frozen, submitted=(), *, immutable=(), label="execution"):
    """Verify immutable producer pins and the complete current execution closure."""
    import target_dense_timing_matrix as timing

    frozen = {str(Path(path).resolve()): digest
              for path, digest in timing.execution_source_hashes(frozen).items()}
    timing.require(frozen, f"{label} source manifest is empty")
    immutable = {str(path) for path in timing.execution_source_paths(immutable)}
    timing.require(immutable <= frozen.keys(), f"{label} immutable source manifest is incomplete")
    verdict = timing.verify_hashes(frozen)
    timing.require(any(Path(path).is_relative_to(timing.TARGET) for path in frozen),
            f"{label} target source manifest is empty or incomplete")
    target_paths = {path for path in frozen if Path(path).is_relative_to(timing.TARGET) or path in immutable}
    timing.require(all(verdict[path] for path in target_paths),
            f"{label} target or immutable source changed or is incomplete")

    # Only the flat harness owns these imports. Package and pytest sources stay
    # in the full digest check; path-loaded execution dependencies are walked below.
    integration = Path(timing.__file__).resolve().parent
    entries = [path for key in frozen if (path := Path(key)).parent == integration and path.suffix == ".py"]
    names = {path.name for path in entries}
    reachable = timing.task_module_sources(entries,
        include_memory=bool(names & {"memory_pilot.py", "memory_pilot_work.py", "fit_wire_preparation.py"}),
        include_operand_pilot="operand_pilot_protocol.py" in names,
        include_cp=bool(names & timing.CP_ONLY_MODULES))
    missing = {str(path) for path in reachable} - frozen.keys()
    moved = {path for path, current in verdict.items() if not current and path not in target_paths}
    target, drift = timing.target_source_drift(frozen, submitted, immutable=immutable)
    if moved or missing:
        timing.require(isinstance(submitted, dict),
                f"{label} source changed without a complete refreeze: {sorted(moved | missing)}")
        manifest = {str(Path(path).resolve()): digest
                    for path, digest in timing.execution_source_hashes(submitted).items()}
        required = frozen.keys() | {str(path) for path in reachable}
        timing.require(required <= manifest.keys(),
                f"{label} source changed without a complete refreeze: {sorted(required - manifest.keys())}")
        timing.require(all(timing.verify_hashes(manifest).values()), f"{label} refrozen source digest is not current")
        drift = {"refrozen": sorted(moved | missing), "unobserved": []}
    return target, drift


def released_native_reference(case, paths, native_marker=None, *, task=None):
    import target_dense_timing_matrix as timing
    import qwen_operand_archive as archive

    paths = set(paths)
    native_marker = native_marker or case.native_timing_marker
    task = timing.TASK if task is None else Path(task).resolve(strict=True)
    native = {key: task / f"{case.prefix}_native_timing_{key}_{native_marker}.json"
              for key in ("plan", "submission", "business", "verified")}
    for key, path in native.items():
        timing.require(path.is_file(), f"{case.name}: missing released native off/NVTX timing reference ({key}): {path}")
    timing.require(case.pilot_steps is None, f"{case.name}: pilot cannot supply a formal native timing reference")
    # A copied pilot must refuse in any slot, even if its owner and verifier
    # agree on the copied bytes. Pilot windows retain the formal timing stem.
    receipts = {key: json.loads(path.read_bytes()) for key, path in native.items()}
    for receipt in receipts.values():
        timing.ordinary_capture(receipt)
    if case.dense_te:
        timing.require(all(receipts[k].get('case') == case.name for k in ('plan', 'business', 'submission')),
                'Foreign native timing case')
    owner, verified = receipts["submission"], receipts["verified"]
    timing.require(owner["case"] == case.name and owner["marker"] == native_marker
            and owner["terminal"]["phase"] == "Succeeded" and owner["owner_exit_code"] == 0
            and owner["freeze_released"] and owner["source_hashes_unchanged"] and owner["image"] == timing.IMAGE
            and owner["matrix_sha256"] == timing.sha256(native["plan"]) and verified["passed"]
            and verified["release_evidence"] == owner["source_release_evidence"]
            and verified["business_sha256"] == timing.sha256(native["business"]),
            "Replay retry requires the released native timing reference")
    records = task
    if archive.registered(case):
        plan = receipts["plan"]
        for key, field in (("plan", "plan_path"), ("submission", "receipt_path"),
                           ("business", "local_report"), ("verified", "verified_path")):
            timing.require(plan[field] == owner[field] == str(native[key]),
                           f"Qwen native {key} was not published at its planned path")
        timing.require(all(owner[key] == plan[key] for key in
                           ("prerequisite_records", "source_sha256", "commands")),
                       "Qwen native owner does not match its frozen plan")
        records = Path(plan["prerequisite_records"]).resolve(strict=True)
    capture_sources = archive.native_timing_capture_sources(case, owner, records)
    paths.update(native.values())
    target, drift = require_current_execution_source_closure(
        owner["source_sha256"], {str(path): timing.sha256(path) for path in paths},
        label="native timing reference")
    paths = sorted(paths)
    evidence = timing.prerequisites(paths, case, records)
    if archive.registered(case):
        archive.require_matched_timing(case, receipts, evidence)
    evidence["harness_source_drift"]["native_timing_submission"] = drift
    evidence["native_capture_sha256"] = capture_sources
    evidence["native_timing_reference"] = {"marker": native_marker,
                                           **{key: str(path) for key, path in native.items()}}
    return paths, evidence

