"""Source-bound, complete-step Dense timing matrix and CPU-only validation helpers."""

import argparse
import ast
import copy
import errno
import os
from tempfile import NamedTemporaryFile
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache, reduce
import importlib.machinery
import importlib.util
import hashlib
import json
import math
from operator import add
from pathlib import Path
import re
import stat
import sys

import target_timing_cases as registry
from target_timing_cases import CASES, IMAGE, get_case, training_arguments


ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
ORIGINAL = Path("/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory") / TASK.name
TARGET = Path("/data/ycfeng/tmp/megatron-target-685fb8b")
PYTHON = "/data/ycfeng/envs/megatron-core020-cu130/bin/python"
CLOUD = Path("/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112")
MODES = ("off", "on", "nvtx", "on_nvtx")
TERMINAL_PHASES = ("Succeeded", "Failed", "Stopped")
LIVE_PHASES = ("Pending", "Starting", "Running")
MARKER = get_case("dense").marker
DEFAULT_MATRIX = TASK / f"target_dense_timing_plan_{MARKER}.json"
APPROVAL_REGISTRY = Path(__file__).with_name("target_timing_resource_approvals.py").resolve()
SPENDING_APPROVAL_REGISTRY = Path(__file__).with_name("t05_spending_approvals.py").resolve()
APPROVAL_REGISTRIES = frozenset((APPROVAL_REGISTRY, SPENDING_APPROVAL_REGISTRY))
# These modules are CP-only harnesses. They may be included explicitly by Phase C,
# but must not silently enter the Phase M execution closure through conditional imports.
CP_ONLY_MODULES = frozenset({
    'context_attention_landmarks.py', 'context_budget.py', 'context_budget_analysis.py',
    'context_budget_diagnostic.py', 'context_budget_protocol.py', 'context_exchanges.py',
    'context_operand_runtime.py', 'context_operands.py', 'context_readiness.py',
    'context_replay_completion.py', 'cp_p2p_protocol.py', 'fit_screen_memory.py',
    'late_peer_native.py', 'late_peer_plan.py', 'late_peer_profile.py',
    'late_peer_rule.py', 'regime_acquisition.py', 'report_late_peer.py',
    'submit_late_peer.py',
})
PHASE_M_TENANT_MOUNT = "juicefs+s3://oss.i.shaipower.com/tenant:/mnt/shared-storage/tenant"


def phase_m_mounts():
    """Return the complete Phase M mount contract, including the SDK tenant mount."""
    return (*registry.CLOUD_MOUNTS, PHASE_M_TENANT_MOUNT)

# These modules are loaded by path at runtime, so the AST import walk cannot discover them.
# Keep this table beside the closure walker so every caller gets the same execution manifest.
DYNAMIC_SOURCE_PATHS = {
    # Fake timing workers load the native capture modules by path.
    "target_dense_fake_work.py": (
        "target_dense_replay.py", "target_work_audit.py", "capture_target_native.py",
        "megatron/profiler/cmd.py", "megatron/profiler/core020_capture.py",
    ),
    "target_qwen_fake_work.py": (
        "target_dense_replay.py", "target_work_audit.py", "capture_target_native.py",
        "megatron/profiler/cmd.py", "megatron/profiler/core020_capture.py",
    ),
    "capture_target_native.py": (
        "target_work_audit.py", "target_qwen_work_audit.py", "target_moe_work_audit.py",
        "target_reduction_capture.py", "dense_reduction_replay.py", "audit_old_dense_work.py",
        "megatron/profiler/cmd.py", "megatron/profiler/core020_capture.py",
        "megatron/profiler/cp_primitives.py", "megatron/profiler/core020_process_groups.py",
    ),
    # core020_capture loads this module with spec_from_file_location(), so every
    # entrypoint that loads core020_capture must inherit the same runtime source pin.
    "core020_capture.py": ("megatron/profiler/cp_primitives.py",),
    "probe_target_capture.py": (
        "megatron/profiler/cmd.py", "megatron/profiler/core020_capture.py",
    ),
    "probe_target_process_groups.py": ("megatron/profiler/core020_process_groups.py",),
    "probe_target_p2p_metadata.py": ("megatron/profiler/core020_process_groups.py",),
    "probe_target_model_constructors.py": ("megatron/profiler/core020_process_groups.py",),
    "probe_target_gradient_buckets.py": (
        "probe_target_capture.py", "target_dense_replay.py", "target_work_audit.py",
        "megatron/profiler/cmd.py", "megatron/profiler/core020_capture.py",
    ),
    "probe_cmd_replay_timing.py": ("megatron/profiler/cmd.py",),
    "probe_target_loss_scale_provenance.py": (
        "megatron/profiler/cmd.py", "megatron/profiler/core020_capture.py",
    ),
    "nsys_oracle_probe.py": ("megatron/profiler/cmd.py",),
    "nsys_autograd_probe.py": ("megatron/profiler/cmd.py",),
    "prepare_qwen_pipeline_replay.py": ("audit_old_dense_work.py",),
    "target_rank_groups.py": ("megatron/profiler/sim_parallel_state.py",),
    "build_active_compute_trace.py": (
        "analyze_nsys_launches.py", "megatron-sim-engine/tools/data_prep/common/megatron_trace_utils.py",
    ),
    "analyze_nsys_launches.py": ("tests/performance/analyze_nsys_cmd_kernel_breakdown.py",),
    "target_dense_timing_matrix.py": ("megatron-sim-engine/src/core/megatron_trace.py",),
    "prepare_target_overlap_cpu.py": ("capture_target_native.py",),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def write_json(path, value, exclusive=False):
    # Readers (including sibling submitters) see either complete revision.
    path = Path(path)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fchmod(stream.fileno(), 0o644)
            if exclusive:
                os.link(temporary, path)
            else:
                os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def expected_counts(rank, mode, case="dense", native_business=None):
    case = get_case(case)
    require(rank in range(case.world) and mode in MODES, "Invalid case rank or observation mode")
    timed = mode in ("on", "on_nvtx")
    width = case.microbatches
    coarse = {"get_batch": width, "forward_step": width, "backward_step": width,
              "dp_allreduce": 1, "optimizer_step": 3}
    if rank in case.stage_ranks(case.pp - 1):
        coarse["loss_func"] = width
    pp = {}
    if rank not in case.stage_ranks(case.pp - 1):
        pp.update(send_forward=width, recv_backward=width)
    if rank not in case.stage_ranks(0):
        pp.update(recv_forward=width, send_backward=width)
    if case.overlap_grad_reduce and native_business is None:
        native_business = json.loads(case.evidence(TASK)["native_business"].read_text())
    bucket_layout = case.bucket_layout(rank, native_business) if case.overlap_grad_reduce else []
    bucket_events = len(bucket_layout) if timed else 0
    result = {"recorded_steps": 15, "warmup_steps": 5, "measured_steps": 10,
            "pipeline_receives": 15 * sum(n for name, n in pp.items() if name.startswith("recv_")), "strict_reductions": 15,
            "coarse_per_measured_step": coarse if timed else {},
            "pp_per_measured_step": pp if timed else {},
            "coarse_records": sum(coarse.values()) * 10 if timed else 0,
            "pp_records": 10 * sum(pp.values()) if timed else 0,
            "raw_records": (sum(coarse.values()) + sum(pp.values())) * 10 if timed else 0,
            "profile_required": mode in ("nvtx", "on_nvtx")}
    if case.overlap_grad_reduce:
        result.update(ddp_grad_comm_per_measured_step=bucket_events,
            ddp_grad_comm_records=bucket_events * 10, ddp_bucket_layout=bucket_layout)
    return result


def rank_commands(cloud, rank, case="dense", native_business=None):
    case = get_case(case)
    rows = []
    for repetition in range(3):
        for mode in MODES:
            tag = f"repetition{repetition}_rank{rank}_{mode}"
            directory = Path(cloud) / f"rank{rank}" / tag
            samples = directory / "samples"
            if case.family == "dense":
                command = [PYTHON, "-u", str(Path(__file__).with_name("target_dense_fake_work.py")),
                           "--target-source", str(TARGET), "--native-directory", str(case.native_directory()),
                           "--qualification-report", str(case.evidence(TASK)["qualification"] if case.configuration else case.qualification_directory() / "qualification.json"),
                           "--output-directory", str(samples), "--rank", str(rank),
                           "--timing-mode", mode, "--warmup-steps", "5"]
                if case.configuration is not None:
                    command.extend(("--case", case.name))
            else:
                command = [PYTHON, "-u", str(Path(__file__).with_name("target_qwen_fake_work.py")),
                    "--target-source", str(TARGET), "--native-directory", str(case.native_directory()),
                    "--qualification-report", str(case.evidence(TASK)["qualification"] if case.overlap_grad_reduce
                        else case.qualification_directory() / "qualification.json"),
                    "--output-directory", str(samples), "--case", case.name, "--rank", str(rank),
                    "--timing-mode", mode, "--warmup-steps", "5"]
            expected = expected_counts(rank, mode, case, native_business)
            profile = directory / "capture.nsys-rep" if expected["profile_required"] else None
            if profile:
                command = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none",
                           "--cpuctxsw=none", "--output=" + str(directory / "capture"), *command]
            row = {"repetition": repetition, "rank": rank, "mode": mode, "tag": tag,
                         "directory": str(directory), "output_directory": str(samples),
                         "log": str(directory / "fake.log"),
                         "rank_business": str(samples / "business.json"),
                         "trace": str(samples / f"rank{rank}.txt"),
                         "profile": str(profile) if profile else None,
                         "command": command, "expected": expected}
            if case.configuration is not None:
                row["case"] = case.name
            rows.append(row)
    if case.family != "dense" and not case.overlap_grad_reduce:
        first = next(row for row in rows if row["repetition"] == 0 and row["mode"] == "on")
        rows.remove(first)
        rows.insert(0, first)
        for row in rows:
            row["case"] = case.name
    return rows


def _verify_flat_module_import(resolved: Path):
    if resolved.suffix != '.py' or resolved.stem == '__init__':
        return
    importlib.invalidate_caches()
    directory, stem = resolved.parent, resolved.stem
    package = directory / stem
    if package.is_symlink() or (package.is_dir() and any(package.glob('__init__.*'))):
        raise ValueError(f'Unsupported local package module: {package}')
    for sibling in directory.glob(stem + '.*'):
        if sibling != resolved and sibling.suffix in {'.pyc', '.pyo', '.so', '.pyd'}:
            raise ValueError(f'Unsupported competing module artifact: {sibling}')
    spec = importlib.machinery.PathFinder.find_spec(stem, [str(directory)])
    require(spec is not None and spec.submodule_search_locations is None and spec.origin is not None
            and Path(spec.origin).resolve() == resolved, f'Unsupported local package module or shadowed import: {resolved}')


def _checked_local_source(path: Path) -> Path:
    raw = Path(path)
    try:
        require(not raw.is_symlink(), f'Local source is a symlink: {raw}')
        resolved = raw.resolve(strict=True)
        require(resolved.is_relative_to(ROOT), f'Source escapes local checkout: {raw}')
        require(resolved.is_file(), f'Local source is not a regular file: {raw}')
    except (OSError, RuntimeError) as exc:
        raise ValueError(f'Missing regular file or unresolvable local source: {raw}') from exc
    _verify_flat_module_import(resolved)
    return resolved


_EXTERNAL_IMPORTS = {'brainpp', 'matplotlib', 'megatron', 'numpy', 'pandas', 'pretrain_gpt',
                     'pretrain_llama', 'pytest', 'src', 'steptron', 'torch', 'transformer_engine',
                     'triton', 'xgboost'}
_HARNESS_PACKAGES = ('tests.integration.megatron_fidelity', 'megatron_fidelity')


def _task_imports(node, path, integration):
    """Yield the search directory, module name and whether a harness file is mandatory."""
    if isinstance(node, ast.ImportFrom) and node.level:
        require(node.level <= len(path.relative_to(ROOT).parts),
                f'Relative import escapes local checkout: {path}:{node.lineno}')
        for name in ([node.module] if node.module else [a.name for a in node.names]):
            yield path.parents[node.level - 1], name, True
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
        for name in names:
            for package in _HARNESS_PACKAGES:
                if name == package:
                    # The harness itself is a namespace; from-imports name its modules.
                    if isinstance(node, ast.ImportFrom):
                        for alias in node.names:
                            yield integration, alias.name, True
                    break
                if name.startswith(package + '.'):
                    yield integration, name[len(package) + 1:], True
                    break
            else:
                # This backend imports its predictor from the configured external checkout.
                if (name == "collective_sim_core" and path ==
                        ROOT / "megatron-sim-engine/src/core/cc_backend/collective_sim_backend.py"):
                    continue
                yield integration, name, False


def is_approval_registry(path):
    return Path(path).resolve() in APPROVAL_REGISTRIES


def execution_source_paths(paths):
    """Return execution and readiness sources without mutable admission data."""
    return {Path(path).resolve() for path in paths if not is_approval_registry(path)}


def execution_source_hashes(hashes):
    """Return source pins for execution code, excluding mutable admission data."""
    return {path: digest for path, digest in hashes.items() if not is_approval_registry(path)}


def task_module_sources(entries, *, include_memory=False, include_operand_pilot=False, include_cp=False):
    # These conditional imports run only in the separate fit/marked protocol. Walk
    # them for its owners; a formal replay must not acquire its proof dependencies.
    optional = set() if include_memory or include_operand_pilot else {'memory_pilot', 'memory_pilot_work', 'fit_wire_preparation'}
    if not include_operand_pilot:
        optional.update(('operand_pilot_protocol', 'operand_pilot_costs', 'operand_pilot_bounds', 'run_operand_pilot_modes',
                         'submit_operand_pilot_modes', 'operand_pilot_evidence'))
    integration = Path(__file__).parent
    pending = list(entries)
    found = set()
    while pending:
        path = _checked_local_source(pending.pop())
        if not include_cp and path.name in CP_ONLY_MODULES:
            continue
        if is_approval_registry(path):
            continue
        if path in found:
            continue
        found.add(path)
        for relative in DYNAMIC_SOURCE_PATHS.get(path.name, ()):
            candidate = (ROOT / relative) if "/" in relative else (integration / relative)
            pending.append(candidate)
        for node in ast.walk(ast.parse(path.read_text())):
            for directory, name, explicit_local in _task_imports(node, path, integration):
                stem, nested, _ = name.partition('.')
                if stem in optional:
                    continue
                module, package = directory / (stem + '.py'), directory / stem
                if package.is_symlink() or (package.is_dir() and any(package.glob('__init__.*'))):
                    raise ValueError(f'Unsupported local package module: {package}')
                if not explicit_local and (stem in sys.stdlib_module_names or stem in _EXTERNAL_IMPORTS):
                    if not module.is_symlink() and not module.exists():
                        continue
                require(not nested, f'Unsupported local package module: {package}')
                if isinstance(node, ast.ImportFrom) and node.level and not (module.is_symlink() or module.exists()):
                    raise ValueError(f'Missing relative module file: {module}')
                # Unknown absolute imports must resolve to a checked local file, even if deleted.
                if include_cp or module.name not in CP_ONLY_MODULES:
                    pending.append(module)
    # Dynamic modules were queued above, so their own imports were traversed by
    # the same closure walk. This keeps path-loaded and ordinary imports under one
    # fail-closed source manifest.
    return execution_source_paths(found)


def require_context_evidence(case, files):
    if not (case.dense_te or case.context_operands):
        return
    missing = {
        'native_submission': 'released native operand capture owner',
        'native_business': 'all-rank timing-off native operand recording',
        'native_verified': 'native operand release verification',
        'qualification': 'all-rank operand qualification',
        'qualification_submission': 'released operand qualification owner',
        'readiness': 'case-bound CPU operand readiness',
        'cpu_qualification': 'all-rank CPU argument qualification',
    }
    for key, measurement in missing.items():
        if not files[key].is_file():
            why = f'{case.name}: missing {measurement}'
            if case.context_operands:
                from context_operands import need
                need(False, 'all', 'manifest binding', f'{why}: {files[key]}')
            raise FileNotFoundError(errno.ENOENT, why, files[key])


def operand_evidence(case="dense", task=None):
    case = get_case(case)
    import qwen_operand_archive as archive
    if archive.registered(case):
        return archive.selected_files(case, Path(task or TASK))
    return case.evidence(task or TASK)


DENSE_RECONSTRUCTION_MODULES = (
    "qualify_target_dense_operands.py", "dense_reduction_replay.py", "target_work_audit.py",
    "target_timing_cases.py", "audit_old_dense_work.py", "compare_dense_work_audits.py", "target_dataloader_flags.py",
)


def dense_readiness_sources(case, ready, native_submission):
    from dense_cpu_readiness import observed_sources, target_owner
    try:
        return observed_sources(ready, target_owner(case, native_submission)[1]).values()
    except (KeyError, TypeError, IndexError, AttributeError, OSError, OverflowError) as error:
        raise ValueError(f"Dense CPU readiness: malformed or unavailable evidence: {error}") from error


def dense_preparation_sources(task=None):
    """Freeze Dense replay inputs before a new fit or simulator admission exists."""
    integration = Path(__file__).parent
    paths = task_module_sources([integration / "target_dense_fake_work.py"])
    paths.update(TARGET.rglob("*.py"))
    paths.update(integration / name for name in (
        "target_dense_timing_matrix.py", "run_target_dense_timing_matrix.py",
        "submit_target_dense_timing_matrix.py", "release_target_dense_timing_matrix.py", "target_timing_cases.py"))
    paths.update(ROOT / "megatron/profiler" / name for name in ("core020_capture.py", "cp_primitives.py", "cmd.py"))
    evidence = operand_evidence("dense", task)
    paths.update(evidence[name] for name in (
        "native_submission", "native_business", "native_verified", "cpu_qualification",
        "qualification_submission", "qualification"))
    paths.add(evidence["readiness"])
    ready = json.loads(evidence["readiness"].read_bytes())
    paths.update(dense_readiness_sources(get_case("dense"), ready, evidence["native_submission"]))
    paths.update(integration / name for name in DENSE_RECONSTRUCTION_MODULES)
    return sorted(execution_source_paths(paths))


def source_paths(case="dense", task=None):
    case = get_case(case)
    integration = Path(__file__).parent
    if case.configuration is not None:
        evidence = case.evidence(task or TASK)
        require_context_evidence(case, evidence)
        paths = task_module_sources([integration / f"target_{case.family}_fake_work.py"],
                                    include_operand_pilot=case.attention_deterministic,
                                    include_cp=case.context_operands is not None)
        paths.update(TARGET.rglob("*.py"))
        paths.update(integration / name for name in (
            "target_timing_cases.py", "target_dense_timing_matrix.py", "run_target_dense_timing_matrix.py",
            "submit_target_dense_timing_matrix.py", "release_target_dense_timing_matrix.py",
            "target_dense_replay.py", "target_work_audit.py", "dense_reduction_replay.py",
            f"qualify_target_{case.family}_operands.py", "submit_target_dense_overlap_qualification.py",
            "run_target_dense_overlap_qualification.py", "prepare_target_dense_overlap_timing_cpu.py",
            "probe_target_gradient_buckets.py", "capture_target_native.py"))
        paths.update(ROOT / "megatron/profiler" / name for name in ("core020_capture.py", "cp_primitives.py", "cmd.py"))
        paths.update(path for path in evidence.values() if path is not None and Path(path).is_file())
        business = json.loads(evidence["native_business"].read_text())
        paths.add(Path(business["configuration_report"]))
        qualified = json.loads(evidence["qualification"].read_text())
        paths.update(Path(path) for path in qualified["source_sha256"])
        qualification_owner = json.loads(evidence["qualification_submission"].read_text())
        paths.update(Path(path) for path in qualification_owner["source_sha256"])
        readiness = json.loads(evidence["readiness"].read_text())
        paths.update(Path(path) for path in readiness["source_sha256"])
        return sorted(execution_source_paths(paths))
    if case.family != "dense":
        import qwen_operand_archive as archive
        evidence = operand_evidence(case, task)
        paths = task_module_sources([integration / "target_qwen_fake_work.py"])
        paths.update(TARGET.rglob("*.py"))
        paths.update(integration / name for name in (
            "target_timing_cases.py", "target_dense_timing_matrix.py", "run_target_dense_timing_matrix.py",
            "submit_target_dense_timing_matrix.py", "release_target_dense_timing_matrix.py"))
        paths.update(ROOT / "megatron/profiler" / name for name in ("core020_capture.py", "cp_primitives.py", "cmd.py"))
        paths.update(evidence.values())
        if archive.registered(case):
            _, plan = archive.read_plan(case, Path(task or TASK))
            archive.require_qualification_owner(case, Path(task or TASK), plan, archive.read(evidence['qualification_submission']))
            paths.update(archive.source_paths(case, Path(task or TASK), evidence))
            return sorted(execution_source_paths(paths))
        business = json.loads(evidence["native_business"].read_text())
        paths.add(Path(business["configuration_report"]))
        qualified = json.loads(evidence["qualification"].read_text())
        paths.update(Path(path) for path in qualified["source_sha256"])
        qualification_owner = json.loads(evidence["qualification_submission"].read_text())
        paths.update(Path(path) for path in qualification_owner["source_sha256"])
        return sorted(execution_source_paths(paths))
    from prepare_target_dense_timing import preparation_record, read_preparation
    preparation = read_preparation(task or TASK)
    return sorted(execution_source_paths(
        set(dense_preparation_sources(task)) | {preparation_record(task or TASK)}
        | set(map(Path, preparation["source_sha256"])) | set(map(Path, preparation["input_sha256"]))))


def verify_hashes(hashes):
    verdict = {}
    for path, expected in hashes.items():
        try:
            verdict[path] = sha256(path) == expected
        except OSError:
            verdict[path] = False
    return verdict


def target_source_drift(frozen, submitted=(), *, immutable=()):
    """Split execution sources into target and harness entries that moved.

    A released artifact stays valid only while the target source it observed is unchanged, so
    those digests and any explicit immutable inputs gate consumption. The harness files keep
    evolving; the artifact's content checks establish that it still describes this case, so we
    report their movement instead of blocking it. Mutable budget admission data is excluded
    before this comparison. ``refrozen`` entries are recorded again by the submission being
    prepared; ``unobserved`` entries moved without any receipt noting it.
    """
    frozen = {str(path): digest for path, digest in frozen.items()
              if not is_approval_registry(path)}
    submitted = execution_source_paths(submitted)
    immutable = {str(path) for path in execution_source_paths(immutable)}
    verdict = verify_hashes(frozen)
    under_target = {path: passed for path, passed in verdict.items()
                    if Path(path).is_relative_to(TARGET) or path in immutable}
    submitted = {str(path) for path in submitted}
    moved = [path for path, passed in verdict.items() if not passed and path not in under_target]
    drift = {"refrozen": sorted(path for path in moved if path in submitted),
             "unobserved": sorted(path for path in moved if path not in submitted)}
    return under_target, drift


def local_execution_sources(frozen):
    """Walk local imports from the producer manifest using its enabled protocols."""
    entries = [Path(path) for path in frozen
               if Path(path).is_relative_to(ROOT) and Path(path).suffix == ".py"]
    names = {path.name for path in entries}
    return task_module_sources(entries,
        include_memory=bool(names & {"memory_pilot.py", "memory_pilot_work.py", "fit_wire_preparation.py"}),
        include_operand_pilot="operand_pilot_protocol.py" in names,
        include_cp=bool(names & CP_ONLY_MODULES))


def require_current_execution_source_closure(frozen, submitted=(), *, immutable=(), label="execution"):
    """Verify immutable producer pins and the complete current execution closure."""
    frozen = {str(Path(path).resolve()): digest
              for path, digest in execution_source_hashes(frozen).items()}
    require(frozen, f"{label} source manifest is empty")
    immutable = {str(path) for path in execution_source_paths(immutable)}
    require(immutable <= frozen.keys(), f"{label} immutable source manifest is incomplete")
    verdict = verify_hashes(frozen)
    require(any(Path(path).is_relative_to(TARGET) for path in frozen),
            f"{label} target source manifest is empty or incomplete")
    target_paths = {path for path in frozen if Path(path).is_relative_to(TARGET) or path in immutable}
    require(all(verdict[path] for path in target_paths),
            f"{label} target or immutable source changed or is incomplete")

    reachable = local_execution_sources(frozen)
    missing = {str(path) for path in reachable} - frozen.keys()
    moved = {path for path, current in verdict.items() if not current and path not in target_paths}
    target, drift = target_source_drift(frozen, submitted, immutable=immutable)
    if moved or missing:
        require(isinstance(submitted, dict),
                f"{label} source changed without a complete refreeze: {sorted(moved | missing)}")
        manifest = {str(Path(path).resolve()): digest
                    for path, digest in execution_source_hashes(submitted).items()}
        required = frozen.keys() | {str(path) for path in reachable}
        require(required <= manifest.keys(),
                f"{label} source changed without a complete refreeze: {sorted(required - manifest.keys())}")
        require(all(verify_hashes(manifest).values()), f"{label} refrozen source digest is not current")
        drift = {"refrozen": sorted(moved | missing), "unobserved": []}
    return target, drift


def require_current_capture_sources(frozen):
    """Match the capture files actually pinned by a native owner to this checkout."""
    current = {}
    profiler = (ROOT / "megatron/profiler").resolve()
    for filename, digest in frozen.items():
        if "/megatron/profiler/" not in filename:
            continue
        relative = Path(filename.rsplit("/megatron/profiler/", 1)[1])
        path = (profiler / relative).resolve()
        require(path.is_relative_to(profiler) and path.is_file() and sha256(path) == digest,
                f"Native timing capture source changed; recapture with the current source: {relative}")
        current[str(relative)] = digest
    require({"core020_capture.py", "cmd.py"} <= current.keys(),
            "Native timing reference did not pin the capture and CMD sources")
    return current


def readiness_source_drift(receipt, submitted):
    if "target_source" in receipt:
        require(Path(receipt["target_source"]).resolve() == TARGET,
                "CPU readiness observed a different target checkout")
    target, drift = require_current_execution_source_closure(
        receipt["source_sha256"],
        submitted if isinstance(submitted, dict) else {str(path): sha256(path) for path in submitted},
        label="CPU readiness")
    return drift


def verify_traversable(path):
    require(all(parent.stat().st_mode & stat.S_IXOTH for parent in Path(path).parents),
            f"Worker source has a non-traversable parent: {path}")


def verify_readable(paths):
    for path in paths:
        path = Path(path)
        require(bool(path.stat().st_mode & stat.S_IROTH), f"Worker source is not world-readable: {path}")
        verify_traversable(path)


def require_dense_release_owner(owner):
    require(isinstance(owner, dict) and owner.get("freeze_released") is True
            and type(owner.get("owner_exit_code")) is int and owner["owner_exit_code"] == 0
            and isinstance(owner.get("terminal"), dict) and owner["terminal"].get("phase") == "Succeeded"
            and isinstance(owner.get("source_sha256"), dict), "Dense original native/qualification owner is not released")


def require_dense_recorder(case, files, owner, verifier):
    require_dense_release_owner(owner)
    ordinary_capture(owner)
    require(owner.get("case") == case.name and owner.get("marker") == case.native_marker and owner.get("image") == IMAGE
            and owner.get("source_hashes_unchanged") is True, "Dense native recording is foreign or its sources changed")
    require(isinstance(verifier, dict) and verifier.get("passed") is True
            and verifier.get("business_sha256") == sha256(files["native_business"])
            and isinstance(owner.get("source_release_evidence"), dict)
            and verifier.get("release_evidence") == owner["source_release_evidence"], "Unbound verified native business")
    digest = sha256(files["cpu_qualification"])
    require(owner.get("qualification_sha256") == owner["source_sha256"].get(owner.get("cpu_qualification")) == digest,
            "Dense CPU argument qualification is stale or unbound")
    return digest


def check_frozen_native_inputs(case, files, native_owner, native_verified, qualification_owner,
                               *, owner_bytes=None, business_digest=None, verifier_bytes=None):
    """Verify that the qualification owner froze the exact native submission, business, and verifier bytes."""
    owner_bytes = files["native_submission"].read_bytes() if owner_bytes is None else owner_bytes
    verifier_bytes = files["native_verified"].read_bytes() if verifier_bytes is None else verifier_bytes
    business_digest = sha256(files["native_business"]) if business_digest is None else business_digest
    require(isinstance(native_owner, dict) and isinstance(native_verified, dict) and isinstance(qualification_owner, dict),
            "Invalid native release receipts")
    require(native_owner.get("freeze_released") is True and type(native_owner.get("owner_exit_code")) is int
            and native_owner["owner_exit_code"] == 0
            and isinstance(native_owner.get("terminal"), dict)
            and native_owner["terminal"].get("phase") == "Succeeded"
            and native_verified.get("passed") is True
            and native_verified.get("business_sha256") == business_digest
            and native_verified.get("release_evidence") == native_owner.get("source_release_evidence")
            and native_owner.get("source_release_evidence") is not None,
            "Unbound verified native business or terminal owner")
    producer = qualification_owner.get("native_submission")
    require(isinstance(producer, str) and Path(producer).name == files["native_submission"].name
            and producer == native_owner.get("receipt_path"),
            "Unbound native submission in qualification release")
    business_path, verified_path = (str(Path(producer).with_name(files[k].name))
                                    for k in ("native_business", "native_verified"))
    frozen = qualification_owner.get("source_sha256")
    require(native_owner.get("local_report") == qualification_owner.get("native_business") == business_path
            and native_owner.get("verified_path") == qualification_owner.get("native_verified", verified_path) == verified_path
            and isinstance(frozen, dict)
            and frozen.get(producer) == hashlib.sha256(owner_bytes).hexdigest()
            and frozen.get(business_path) == business_digest
            and (verified_path not in frozen or frozen[verified_path] == hashlib.sha256(verifier_bytes).hexdigest()),
            "Unbound native business or verifier in qualification release")


def require_qualification_release(case, files, owner, report, *, owner_report_path=None, native_business_digest=None):
    """Require a released historical owner and validate the independently selected report."""
    require(isinstance(owner, dict) and isinstance(report, dict) and isinstance(owner.get("qualification_report"), str),
            f"{case.name}: invalid qualification release records")
    selected_report_path = files["qualification"].resolve()
    historical_report_path = Path(owner["qualification_report"]).resolve()
    expected_owner_path = (Path(owner_report_path).resolve() if owner_report_path is not None else None)
    require(owner.get("case") == case.name, f"{case.name}: foreign qualification release owner")
    if case.name == "dense" and expected_owner_path is not None and historical_report_path != expected_owner_path:
        # An archive may move the release pair, while its original owner and output stay immutable.
        producer = Path(owner.get("qualification_submission", "")).resolve()
        registered = get_case("dense").evidence(producer.parent)
        require(producer == registered["qualification_submission"] and historical_report_path == registered["qualification"]
                and expected_owner_path == get_case("dense").evidence(files["qualification_submission"].parent)["qualification"]
                and producer.is_file() and expected_owner_path.is_file()
                and sha256(producer) == sha256(files["qualification_submission"])
                and sha256(expected_owner_path) == owner.get("qualification_sha256"),
                "dense: archived qualification is not bound to its original release owner")
        expected_owner_path = historical_report_path
    require(historical_report_path.is_file()
            and (expected_owner_path is None or historical_report_path == expected_owner_path)
            and owner.get("qualification_sha256") == sha256(historical_report_path),
            f"{case.name}: historical qualification report is not bound to its release owner")
    require(owner.get("freeze_released") is True
            and type(owner.get("owner_exit_code")) is int
            and owner["owner_exit_code"] == 0
            and isinstance(owner.get("terminal"), dict)
            and owner["terminal"].get("phase") == "Succeeded"
            and owner.get("source_hashes_unchanged") is True
            and owner.get("source_release_evidence") is not None
            and owner.get("image") == IMAGE,
            f"{case.name}: qualification release is incomplete")
    ordinary_capture(owner)
    if case.name == "dense":
        require(sha256(selected_report_path) == owner["qualification_sha256"],
                "Selected Dense qualification differs from the released output")
        pins = report.get("source_sha256", {})
        require(isinstance(pins, dict) and isinstance(owner.get("source_sha256"), dict),
                "Dense qualification is missing its reconstruction sources")
        modules = {Path(name).name: digest for name, digest in pins.items()}
        require(pins.items() <= owner["source_sha256"].items()
                and len(pins) == len(DENSE_RECONSTRUCTION_MODULES) and modules == {
            name: sha256(Path(__file__).with_name(name)) for name in DENSE_RECONSTRUCTION_MODULES},
            "Dense qualification did not observe the current reconstruction sources")
    selected_report = json.loads(selected_report_path.read_text())
    require(selected_report == report,
            f"{case.name}: selected qualification report bytes differ from the selected evidence")
    ordinary_capture(selected_report)
    released_report = json.loads(historical_report_path.read_text())
    ordinary_capture(released_report)
    for candidate, label in ((released_report, "released"), (selected_report, "selected")):
        require(candidate.get("passed") is True and candidate.get("execution_completed") is True
                and candidate.get("case") == case.name
                and candidate.get("ranks") == case.world
                and candidate.get("steps") == 15
                and candidate.get("total_rank_steps") == case.world * 15,
                f"{case.name}: {label} qualification report is incomplete or foreign")
        if native_business_digest is not None:
            require(candidate.get("native_business_sha256") == native_business_digest,
                    f"{case.name}: {label} qualification report binds different native operands")



def require_qualification_sources(owner, report, report_path, submitted=()):
    """Bind report provenance to the qualification owner's execution inventory."""
    require(isinstance(owner, dict) and isinstance(report, dict),
            "Invalid qualification source records")
    report_path = Path(report_path)
    released_path = Path(owner.get("qualification_report", ""))
    require(released_path.is_file() and report_path.is_file()
            and owner.get("case") == report.get("case")
            and owner.get("qualification_sha256") == sha256(released_path) == sha256(report_path)
            and json.loads(report_path.read_text()) == report,
            "Qualification source owner does not bind the selected report bytes")
    provenance = report.get("source_sha256")
    require(isinstance(provenance, dict) and provenance
            and all(verify_hashes(provenance).values()),
            "Qualification report provenance is missing or stale")
    inventory = owner.get("source_sha256")
    require(isinstance(inventory, dict) and inventory,
            "Qualification owner execution source manifest is empty")
    inventory = execution_source_hashes(inventory)
    require(provenance.items() <= inventory.items(),
            "Qualification report provenance is not frozen by its source owner")
    return require_current_execution_source_closure(
        inventory, submitted, label="qualification owner")


def prerequisites(paths, case="dense", task=None):
    paths = paths if isinstance(paths, dict) else {str(path): sha256(path) for path in paths}
    case = get_case(case)
    if case.configuration is not None:
        files = case.evidence(task or TASK)
        registered_files = get_case(case.name).evidence(task or TASK)
        require_context_evidence(case, files)
        native_owner = json.loads(files["native_submission"].read_text())
        native = json.loads(files["native_business"].read_text())
        native_verified = json.loads(files["native_verified"].read_text())
        qualification_owner = json.loads(files["qualification_submission"].read_text())
        qualified = json.loads(files["qualification"].read_text())
        readiness = json.loads(files["readiness"].read_text())
        if case.context_operands:
            from context_operands import admit, require_owner_release, require_release
            require(case.pilot_steps is None and readiness.get('pilot_steps') is None and
                    readiness.get('context_operand_gates') == case.context_operands,
                    f'CP rank all exchange readiness: formal CPU gates required for {case.name} '
                       '(case-bound structural capture and BF16 wire qualification/replay checks)')
            if case.pilot_steps is None and native.get('pilot_steps') is not None:
                raise ValueError('CP rank all exchange manifest binding: wrong case or pilot native receipt at formal timing matrix')
            _, context_drift = admit(case, native, qualified, sha256(files['native_business']), 'all', paths)
            require_owner_release(case, qualification_owner, 'all')
        require(native_owner.get("freeze_released") is True and type(native_owner.get("owner_exit_code")) is int
                and native_owner["owner_exit_code"] == 0
                and isinstance(native_owner.get("terminal"), dict)
                and native_owner["terminal"].get("phase") == "Succeeded"
                and native_owner.get("source_hashes_unchanged") is True
                and native_owner.get("source_release_evidence") is not None
                and native_owner.get("image") == IMAGE,
                "Native prerequisite is not successfully released")
        require(native_owner.get("case") == case.name, f"{case.name}: foreign native operand release owner")
        ordinary_capture(native_owner)
        # CP operand qualification may be produced by the separately published
        # historical CP producer checkout. The selected report remains bound by
        # bytes and digest; only ordinary cases require the current registry path.
        owner_report_path = None if case.context_operands else registered_files["qualification"]
        require_qualification_release(case, files, qualification_owner, qualified,
                                      owner_report_path=owner_report_path,
                                      native_business_digest=sha256(files["native_business"]))
        require(native["execution_completed"] and native["qualified_native_operands"]
                and native["source_hashes_unchanged"] and native["case"] == case.name
                and native["total_rank_steps"] == case.world * 15
                and [row["rank"] for row in native["ranks"]] == list(range(case.world)),
                "Native overlap operands are incomplete")
        require(native_verified["passed"] and native_verified["business_sha256"] == sha256(files["native_business"]),
                "Native overlap release verification does not bind the business report")
        require(qualified["passed"] and qualified["execution_completed"] and qualified["case"] == case.name
                and qualified["ranks"] == case.world and qualified["steps"] == 15
                and qualified["total_rank_steps"] == case.world * 15
                and qualified["native_business_sha256"] == sha256(files["native_business"])
                and qualified["native_directory"] == str(case.native_directory()),
                "Dense overlap operands are not fully source-bound/qualified")
        if case.dense_te:
            check_frozen_native_inputs(case, files, native_owner, native_verified, qualification_owner)
            from probe_target_model_constructors import check_qualified_attention
            check_qualified_attention(case, native, qualified, native_owner=native_owner, native_verified=native_verified)
        qualified_target, qualified_drift = require_qualification_sources(
            qualification_owner, qualified, files["qualification"], paths)
        cpu = json.loads(files["cpu_qualification"].read_text())
        cpu_target, cpu_drift = require_current_execution_source_closure(
            cpu["source_sha256"], paths, label="Dense overlap CPU qualification")
        require(cpu["passed"] and cpu["execution_completed"] and cpu["case"] == case.name
                and cpu["arguments"] == training_arguments(case, native)
                and cpu_target and all(cpu_target.values()),
                "Dense overlap native CPU preparation is incomplete or stale")
        readiness_drift = readiness_source_drift(readiness, paths)
        require(readiness["passed"] and readiness["execution_completed"]
                and readiness["case"] == case.name,
                "Overlap fake replay CPU readiness is incomplete or stale")
        require(readiness["capture_fixture"]["passed"] and (not case.overlap_grad_reduce or readiness["bucket_fixture"]["passed"]),
                "Overlap capture seam and bucket CPU readiness is incomplete")
        if case.family == "dense":
            require(readiness["replay"]["passed"],
                    "Dense overlap fake replay CPU readiness is incomplete")
        else:
            require(readiness["dense_replay"]["passed"] and readiness["dense_replay"]["cases"]
                    and all(row["passed"] for row in readiness["dense_replay"]["cases"])
                    and readiness["parallel_replay"]["passed"]
                    and readiness["parallel_replay"]["timed_parallel_replay_boundaries_exact"] == 40
                    and readiness["parallel_replay"]["timed_parallel_metadata_records"] == 40,
                    "Qwen overlap CPU timing replay admission incomplete")
        require(native["deterministic_backward"] is case.deterministic_backward,
                "Native operand deterministic_backward differs from case registry")
        arguments = training_arguments(case, native)
        native_target, native_drift = require_current_execution_source_closure(
            native_owner["source_sha256"], paths, label="native operand")
        evidence = {"native_operands_released": True, "native_release_verified": True,
            "qualification_released": True, "cpu_replay_readiness": True, "training_arguments": arguments,
            "native_business_sha256": sha256(files["native_business"]),
            "harness_source_drift": {"native_submission": native_drift,
                "qualification": qualified_drift, "cpu_qualification": cpu_drift, "readiness": readiness_drift}}
        if case.context_operands:
            evidence["harness_source_drift"]["context_native"] = context_drift
        if not case.overlap_grad_reduce:
            require(any(Path(path).name == files["readiness"].name and digest == sha256(files["readiness"])
                        for path, digest in native_owner["source_sha256"].items()),
                    "Native TE submission did not bind this readiness receipt")
            return evidence
        for rank in range(case.world):
            layout = case.bucket_layout(rank, native)
            require(layout and len({json.dumps(row, sort_keys=True) for row in layout}) == len(layout),
                    f"Native rank {rank} has an empty or duplicated bucket layout")
        bucket_collective_orders = {}
        for rank in range(case.world):
            for step in range(15):
                observed = sorted((row for row in qualified["reductions"]
                    if row["step"] == step and rank in row["members"]
                    and row.get("ddp_bucket_metadata") is not None), key=lambda row: row["ordinal"])
                expected = case.bucket_layout(rank, native)
                require([row["ddp_bucket_metadata"] for row in observed]
                    and len(observed) == len(expected)
                    and {json.dumps(row["ddp_bucket_metadata"], sort_keys=True) for row in observed}
                        == {json.dumps(row, sort_keys=True) for row in expected},
                    f"Qualified native bucket order is incomplete for rank {rank} step {step}")
                bucket_collective_orders.setdefault(str(rank), {})[str(step)] = [
                    row["ddp_bucket_metadata"] for row in observed]
        evidence.update(bucket_collective_orders=bucket_collective_orders,
            bucket_layouts={str(rank): case.bucket_layout(rank, native) for rank in range(case.world)},
            native_bucket_layouts={str(rank): len(case.bucket_layout(rank, native)) for rank in range(case.world)})
        return evidence
    if case.family != "dense":
        import qwen_operand_archive as archive
        if archive.registered(case):
            return archive.prerequisites(case, Path(task or TASK), paths)
        files = case.evidence(task or TASK)
        native = json.loads(files["native_submission"].read_text())
        qualification = json.loads(files["qualification_submission"].read_text())
        require(native.get("freeze_released") is True and native.get("owner_exit_code") == 0
                and native.get("case") == case.name
                and native.get("terminal", {}).get("phase") == "Succeeded"
                and native.get("image") == IMAGE
                and native.get("source_hashes_unchanged") is True
                and native.get("source_release_evidence") is not None,
                "Qwen native prerequisite is not successfully released")
        ordinary_capture(native)
        business = json.loads(files["native_business"].read_text())
        qualified = json.loads(files["qualification"].read_text())
        registered_files = get_case(case.name).evidence(task or TASK)
        require_qualification_release(case, files, qualification, qualified,
                                      owner_report_path=registered_files["qualification"],
                                      native_business_digest=sha256(files["native_business"]))
        arguments = training_arguments(case, business)
        require(business["execution_completed"] and business["qualified_native_operands"], "Incomplete native Qwen work")
        require(qualified["passed"] and qualified["execution_completed"] and qualified["case"] == case.name
                and qualified["ranks"] == case.world and qualified["steps"] == 15
                and qualified["native_business_sha256"] == sha256(files["native_business"])
                and qualified["native_directory"] == str(case.native_directory()), "Qwen operands are not source-bound/complete")
        qualified_target, qualified_drift = require_qualification_sources(
            qualification, qualified, files["qualification"], paths)
        native_target, native_drift = require_current_execution_source_closure(
            native["source_sha256"], paths, label="native operand")
        require(sha256(business["configuration_report"]) == business["configuration_report_sha256"], "Qwen configuration source changed")
        configuration = json.loads(Path(business["configuration_report"]).read_text())
        accepted = next(row["arguments"] for row in configuration["cases"] if row["case"] == case.name)
        require(arguments == accepted, "Native timing and fake replay training arguments differ")
        require(business["deterministic_backward"] is case.deterministic_backward,
                "Native operand deterministic_backward differs from case registry")
        ready = json.loads(files["readiness"].read_text())
        require(ready["passed"] and ready["execution_completed"] and ready["dense_replay"]["passed"]
                and ready["parallel_replay"]["timed_parallel_replay_boundaries_exact"] == 40
                and ready["parallel_replay"]["timed_parallel_metadata_records"] == 40, "Qwen CPU timing replay admission incomplete")
        ready_drift = readiness_source_drift(ready, paths)
        require(any("/megatron/profiler/" in path for path in ready["source_sha256"]),
                "Qwen CPU timing replay admission did not freeze the capture")
        return {"operands_qualified_and_released": True, "timing_deterministic_backward": case.deterministic_backward,
                "audit_deterministic_backward": business["deterministic_backward"], "training_arguments": arguments,
                "harness_source_drift": {"native_submission": native_drift,
                    "qualification": qualified_drift, "readiness": ready_drift},
                "routing_reference": "qualified native per-step MoE snapshots and exact parallel replay checks"}
    from prepare_target_dense_timing import preparation_record, read_preparation
    evidence = dense_operand_prerequisites(paths, task)
    preparation = read_preparation(task or TASK)
    evidence.update(get_batch_fit_all_ranks_released=True, four_rank_admission_completed=True,
        admission_capture_sha256=preparation["admission_capture_sha256"], admission_capture_is_current=True,
        dense_preparation_marker=preparation["marker"],
        dense_preparation_record=str(preparation_record(task or TASK)))
    return evidence


def require_dense_native_owner(case, files, prior, native, native_verified, qualification_receipt, cpu):
    """Tie readiness, argument qualification, and replay operands to the same released recorder."""
    cpu_digest = require_dense_recorder(case, files, prior, native_verified)
    require(native.get("case") == case.name, "Dense native business belongs to another case")
    check_frozen_native_inputs(case, files, prior, native_verified, qualification_receipt)
    arguments = training_arguments(case, native)
    require(cpu.get("passed") is True and cpu.get("execution_completed") is True and cpu.get("case") == case.name
            and cpu.get("target_source") == str(TARGET) and cpu.get("arguments") == arguments
            and qualification_receipt.get("cpu_qualification_sha256") == cpu_digest
            and qualification_receipt["source_sha256"].get(qualification_receipt.get("cpu_qualification")) == cpu_digest, "Dense CPU argument qualification is stale or unbound")
    return arguments


def dense_operand_prerequisites(paths, task=None):
    """Qualify the registered Dense operands without depending on a later timing capture."""
    case = get_case("dense")
    files = operand_evidence(case, task)
    prior = json.loads(files["native_submission"].read_text())
    qualification_receipt = json.loads(files["qualification_submission"].read_text())
    qualified = json.loads(files["qualification"].read_text())
    native_path = files["native_business"]
    native = json.loads(native_path.read_text())
    native_verified = json.loads(files["native_verified"].read_text())
    for receipt in (prior, qualification_receipt):
        require_dense_release_owner(receipt)
        ordinary_capture(receipt)
        require(receipt.get("image") == IMAGE, "Native operands/qualification image differs")
    ordinary_capture(qualified)
    ordinary_capture(native)
    require_qualification_release(case, files, qualification_receipt, qualified,
                                  owner_report_path=files["qualification"],
                                  native_business_digest=sha256(native_path))
    require(qualified["passed"] and qualified["execution_completed"]
            and qualified["total_rank_steps"] == 60 and qualified["pipeline_operands"] == 240
            and qualified["native_business_sha256"] == sha256(native_path)
            and qualified["native_directory"] == str(case.native_directory()),
            "Native qualification is not complete/source-bound")
    require(native["execution_completed"] and native["qualified_native_operands"]
            and sorted(row["rank"] for row in native["ranks"]) == list(range(4))
            and all(len(row["steps"]) == 15 for row in native["ranks"]), "Native window is not four complete 15-step ranks")
    cpu = json.loads(files["cpu_qualification"].read_bytes())
    arguments = require_dense_native_owner(case, files, prior, native, native_verified, qualification_receipt, cpu)
    require_current_capture_sources(prior["source_sha256"])
    submitted = paths if isinstance(paths, dict) else {str(path): sha256(path) for path in paths}
    drift = {label: require_current_execution_source_closure(receipt["source_sha256"], submitted, label=label)[1]
             for label, receipt in (("native_submission", prior), ("qualification", qualification_receipt),
                                    ("cpu_qualification", cpu))}
    readiness = json.loads(files["readiness"].read_text())
    from dense_cpu_readiness import require_dense_readiness
    drift["readiness"] = require_dense_readiness(case, readiness, files["native_submission"])
    return {"operands_qualified_and_released": True, "native_business_sha256": sha256(native_path),
            "training_arguments": arguments, "harness_source_drift": drift}


def replay_retry_prerequisites(case, paths):
    """Keep the recording's original readiness and also qualify the current replay sources."""
    from submit_target_overlap_operands import validate_control_readiness

    ready_path = TASK / f"{case.prefix}_timing_cpu_{case.marker}.json"
    ready = json.loads(ready_path.read_text())
    cpu_path = TASK / f"{case.operand_stem}_cpu_{case.marker}.json"
    # Recording-time receipts contain absolute paths from the producing checkout.
    # Keep their bytes bound; validate byte-identical local prerequisite copies.
    recorded = Path(ready["native_cpu_preparation"]["report"])
    require(recorded.name == cpu_path.name and sha256(recorded) == sha256(cpu_path),
            "Readiness qualification differs between checkouts")
    qualified = dict(ready["source_sha256"])
    for path in (cpu_path, case.configuration, Path(__file__).with_name("probe_target_model_constructors.py")):
        original = recorded.parents[2] / path.relative_to(ROOT)
        require(qualified.get(str(original)) == sha256(path), "Readiness prerequisite copy changed")
        qualified[str(path)] = qualified[str(original)]
    validate_control_readiness(case, dict(ready, source_sha256=qualified, native_cpu_preparation={
        **ready["native_cpu_preparation"], "report": str(cpu_path)}), cpu_path)
    paths = set(paths) | {ready_path, cpu_path, *map(Path, ready["source_sha256"])}

    paths, evidence = released_native_reference(case, paths)
    evidence['replay_readiness'] = str(ready_path)
    return paths, evidence


def released_native_reference(case, paths, native_marker=None):
    paths = set(paths)
    native_marker = native_marker or case.native_timing_marker
    native = {key: TASK / f"{case.prefix}_native_timing_{key}_{native_marker}.json"
              for key in ("plan", "submission", "business", "verified")}
    for key, path in native.items():
        require(path.is_file(), f"{case.name}: missing released native off/NVTX timing reference ({key}): {path}")
    require(case.pilot_steps is None, f"{case.name}: pilot cannot supply a formal native timing reference")
    # A copied pilot must refuse in any slot, even if its owner and verifier
    # agree on the copied bytes. Pilot windows retain the formal timing stem.
    receipts = {key: json.loads(path.read_bytes()) for key, path in native.items()}
    for receipt in receipts.values():
        ordinary_capture(receipt)
    if case.dense_te:
        require(all(receipts[k].get('case') == case.name for k in ('plan', 'business', 'submission')),
                'Foreign native timing case')
    owner, verified = receipts["submission"], receipts["verified"]
    require(owner["case"] == case.name and owner["marker"] == native_marker
            and owner["terminal"]["phase"] == "Succeeded" and owner["owner_exit_code"] == 0
            and owner["freeze_released"] and owner["source_hashes_unchanged"] and owner["image"] == IMAGE
            and owner["matrix_sha256"] == sha256(native["plan"]) and verified["passed"]
            and verified["release_evidence"] == owner["source_release_evidence"]
            and verified["business_sha256"] == sha256(native["business"]),
            "Replay retry requires the released native timing reference")
    import qwen_operand_archive as archive
    capture_sources = archive.native_timing_capture_sources(case, owner, TASK)
    paths.update(native.values())
    target, drift = require_current_execution_source_closure(
        owner["source_sha256"], {str(path): sha256(path) for path in paths},
        label="native timing reference")
    paths = sorted(paths)
    evidence = prerequisites(paths, case)
    if archive.registered(case):
        archive.require_matched_timing(case, receipts, evidence)
    evidence["harness_source_drift"]["native_timing_submission"] = drift
    evidence["native_capture_sha256"] = capture_sources
    evidence["native_timing_reference"] = {"marker": native_marker,
                                           **{key: str(path) for key, path in native.items()}}
    return paths, evidence


def elapsed_limit(policy):
    if "version" not in policy:  # Only the exact historic schema-2 policy resolves below.
        return policy["limit_minutes"]
    threshold, margin = policy["preemptible_minutes"], policy["margin_minutes"]
    require(threshold == 120 and type(margin) in (int, float) and 0 < margin < threshold,
            "Invalid low-utilization threshold or margin")
    return threshold - margin


def registered_policy(version):
    require(version in registry.REPLAY_POLICIES, f"Unknown replay policy version: {version}")
    return registry.REPLAY_POLICIES[version]


# Ticket 05 labels the two Nsight observations by their enabled observer.  Keep
# the frozen command tags (nvtx = ranges only, on_nvtx = CMD + ranges).
PILOT_MODES = dict(off="off", on="on", on_nvtx="nvtx", on_nsys="on_nvtx")
REPLICA_IDENTITY_WAIT_SECONDS = 120
UNIT_BOUND_COMPONENT = "replica_identity_wait"
BOUND_COMPONENTS = ('allocation_startup_model_init', 'initial_read', 'reduction_read', 'pipeline_read', 'cp_read',
                    'compute_and_live_checks', 'metadata_verification', 'strict_dependency', 'interstep_transitions',
                    'post_final_step', 'exit_and_profile_flush', 'validation_publication')


def component_inventory(modes, *, measured):
    parts = Counter((m, k) for m in modes for k in BOUND_COMPONENTS)
    if measured:
        parts["unit", UNIT_BOUND_COMPONENT] = 1
    return parts


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _allocation_units(records, base, limit, versioned):
    parts = sorted(k for k in records if k.startswith(base + "_part"))
    if not parts:
        require(base in records, f"{base}: no registered per-rank/unit elapsed bound; missing allocation elapsed estimate "
                "from case-specific operational or measured evidence (startup through worker publication, including cold children and profile flush)")
        require(not versioned or not any(k in records[base] for k in ('members', 'split_reason')),
                f"{base}: partial membership on unsplit unit")
        yield base, MODES
        return
    require(versioned and not base.endswith('/strict') and base not in records and
            parts == [f'{base}_part{i}' for i in range(len(parts))] and 2 <= len(parts) <= len(MODES),
            f'{base}: invalid split units')
    reason = records[parts[0]].get('split_reason')
    require(isinstance(reason, dict) and _number(reason.get('unsplit_upper_elapsed_minutes')) and
            reason['unsplit_upper_elapsed_minutes'] > limit and _number(reason.get('slowest_reader_MBps')) and
            reason['slowest_reader_MBps'] > 0 and isinstance(reason.get('evidence'), str) and reason['evidence'].strip(),
            f'{base}: missing measured split justification')
    groups = [records[k].get('members') for k in parts]
    require(all(isinstance(g, list) and g and all(isinstance(m, str) for m in g) for g in groups),
            f'{base}: empty or invalid split members')
    flat = [m for g in groups for m in g]
    mapping = PILOT_MODES if 'on_nsys' in flat else {m: m for m in MODES}
    require(Counter(flat) == Counter(mapping.keys()) and all(records[k].get('split_reason') == reason for k in parts),
            f'{base}: split is not a justified disjoint partition of all modes')
    flush = reason.get('profile_flush_MBps')
    require(isinstance(flush, dict) and set(flush) == {m for m, actual in mapping.items() if actual in ('nvtx', 'on_nvtx')}
            and all(_number(rate) and rate > 0 for rate in flush.values()),
            f'{base}: missing measured profile flush rates')
    require(all(_number(records[k].get('upper_elapsed_minutes')) for k in parts) and
            sum(records[k]['upper_elapsed_minutes'] for k in parts) + 1e-8 >= reason['unsplit_upper_elapsed_minutes'],
            f'{base}: split components do not cover unsplit bound')
    for key, group in zip(parts, groups):
        components = records[key].get('components')
        require(isinstance(components, list) and all(isinstance(p, dict) for p in components) and
                Counter((p.get('mode'), p.get('component')) for p in components) ==
                component_inventory(group, measured=isinstance(records[key].get("source"), dict)),
                f'{key}: incomplete per-mode split component evidence')
        yield key, [mapping[m] for m in group]


def unit_contract(case, version=None):
    policy, bounds = registered_policy(registry.ACTIVE_POLICY if version is None else version)
    records = registry.resolve_allocation_bounds(bounds.get(case.name, {}))
    limit = elapsed_limit(policy)
    require(case.pilot_steps is None, 'A pilot cannot occupy a formal allocation slot')
    if not records:
        raise ValueError(f'{case.name} rank0/strict: no registered per-rank/unit elapsed bound; missing allocation '
                         'elapsed estimate from case-specific operational or measured evidence (startup through worker publication, including cold '
                         'children and profile flush)')
    require(not case.attention_deterministic or 'version' in policy,
            f'{case.name}: deterministic elapsed estimates require case-bound allocation evidence')
    measured = False
    if "version" in policy:
        evidence_kind = registry.ALLOCATION_EVIDENCE.get(case.name)
        require(evidence_kind in ("operational", "operand-pilot"),
                f"{case.name}: no registered allocation evidence route")
        measured = evidence_kind == "operand-pilot"
    units = {}
    checked = {}
    for rank in range(case.world):
        for unit in ("strict", "rep0", "rep1", "rep2"):
            base = f"rank{rank}/{unit}"
            for key, modes in _allocation_units(records, base, limit, "version" in policy):
                bound = records[key]
                if "version" in policy:
                    require(bound.get('case', None if case.fit_depth is not None else case.name) == case.name,
                            f'{case.name} {key}: foreign or unbound allocation evidence')
                    minutes, parts = bound.get("upper_elapsed_minutes"), bound.get("components")
                    if measured:
                        slots = ['strict'] if unit == 'strict' else bound.get('members', list(PILOT_MODES))
                        from operand_pilot_evidence import measured_bound
                        measured_bound(case, rank, bound, slots, checked)
                    else:
                        require(isinstance(bound.get('source'), str) and bound['source'].strip(), 'Missing source')
                    # Operational receipts used left-to-right addition; Python 3.12 changed sum(float).
                    # Keep that exact published representation on both submission and worker interpreters.
                    add_minutes = math.fsum if measured else lambda values: reduce(add, values, 0.0)
                    require(parts and all(
                            isinstance(part.get("evidence"), str) and part['evidence'].strip() and _number(part.get("minutes"))
                            and part["minutes"] >= 0 for part in parts) and minutes == add_minutes(p["minutes"] for p in parts),
                            f"Incomplete elapsed bound evidence for {case.name} {key}")
                    evidence = {"elapsed_bound": copy.deepcopy(bound)}
                else:
                    minutes, evidence = bound, {}
                require(_number(minutes) and 0 < minutes <= limit,
                        f"Out-of-limit elapsed estimate for {case.name} {key}: {minutes} (cap {limit})")
                units[key] = {**evidence, "minutes": minutes, "dependency": None if unit == "strict" else f"rank{rank}/strict",
                    "attempts": list(range(policy["replacement_count"] + 1)),
                    "directory": key + "/attempt{attempt}", "members": (["strict"] if unit == "strict" else
                        [f"repetition{unit[3:]}_rank{rank}_{mode}" for mode in modes])}
    require(units.keys() == records.keys(), f'{case.name}: unrecognized allocation bound units')
    if checked:
        from operand_pilot_evidence import verify_projection
        verify_projection(case, records, checked)
    return units


def replay_protocol():
    return {"warmup_steps": 5, "measured_steps": 10, "repetitions": 3, "modes": list(MODES),
            "preserve_all_samples": True, "trimming": False, "scaling": False,
            "compute_error_limit": 0.05, "simulated_step_error_limit": 0.10}


def replay_resources(policy, *, include_mounts=False):
    resources = {"gpu": 1, "cpu": policy["runtime"]["cpu"], "memory_mi": 128000, "replicas": 1,
                 "positive_tags": ["H800"], "aggregate_gpu_limit": policy["aggregate_gpu_limit"]}
    if include_mounts:
        resources["mounts"] = list(phase_m_mounts())
    return resources


def _matrix_prerequisites(case, paths, native_marker=None):
    if case.released_timing_marker:
        return replay_retry_prerequisites(case, paths)
    return released_native_reference(case, paths, native_marker)


def prepare_matrix(case="dense", marker=None, native_marker=None):
    case = get_case(case)
    version = registry.allocation_policy(case)
    policy, _ = registered_policy(version)
    units = unit_contract(case, version)
    require(marker and re.fullmatch(r"[A-Za-z0-9_-]+", marker) and marker not in
            (case.marker, case.native_timing_marker), "Use a fresh replay marker")
    cloud = CLOUD / f"{case.prefix}_timing_{marker}"
    paths, evidence = _matrix_prerequisites(case, source_paths(case), native_marker)
    paths = set(paths) | task_module_sources([Path(__file__).with_name(name) for name in
        ("submit_target_dense_timing_matrix.py", "release_target_dense_timing_matrix.py", "run_target_dense_timing_matrix.py")])
    paths = sorted(execution_source_paths(paths))
    files = operand_evidence(case)
    native = json.loads(files["native_business"].read_text())
    qualification = json.loads(files["qualification"].read_text())
    verify_readable(paths)
    commands = [row for rank in range(case.world) for row in rank_commands(cloud, rank, case, native)]
    hashes = {str(path): sha256(path) for path in paths}
    rank_source = native
    if case.family == "qwen" and case.configuration is None:
        rank_source, = (command for command in native["commands"] if command["case"] == case.name)
    inputs = {}
    for rank in range(case.world):
        row, = (row for row in rank_source["ranks"] if row["rank"] == rank)
        initial, = (row for row in qualification["initial_states"] if row["rank"] == rank)
        require(initial["model_optimizer_rng_scheduler_exact"] and all(
            initial[field] == row["initial_state"][field] for field in ("path", "bytes")), "Unqualified initial state")
        inputs[str(rank)] = {"audit": row["report"], "audit_sha256": row["report_sha256"], "initial": initial}
    return {"schema_version": 4, "created_at": datetime.now(timezone.utc).isoformat(), "case": case.name,
        "status": "prepared_not_submitted", "submitted": False, "marker": marker,
        "resource_stage": "replay_unit",
        "cloud_directory": str(cloud), "commands": commands, "prerequisite_evidence": evidence,
        "units": units, "policy": copy.deepcopy(policy), "rank_inputs": inputs,
        "protocol": replay_protocol(), "resources": replay_resources(policy, include_mounts=True),
        "source_sha256": hashes,
        "source_aliases": {str(case.native_directory() / "business.json"): str(files["native_business"]),
            str(case.qualification_directory() / "qualification.json"): str(files["qualification"])},
        "formal_simulator_inputs": [row["trace"] for row in commands if row["mode"] == "on"],
        "verification": {"unique_outputs": len(commands), "planned_rank_steps": len(commands)*15,
            "planned_strict_state_replays": case.world, "planned_strict_state_rank_steps": case.world*15,
            **{"planned_" + name: sum(row["expected"].get(name, 0) for row in commands)
               for name in ("coarse_records", "pp_records", "ddp_grad_comm_records")},
            "gpu_run_completed": False, "formal_accuracy_passed": False}}


def validate_matrix(matrix):
    require(matrix.get("schema_version") in (2, 3, 4), "Replay requires a released-unit matrix")
    case = get_case(matrix["case"])
    marker = matrix["marker"]
    require(re.fullmatch(r"[A-Za-z0-9_-]+", marker) and marker not in (case.marker, case.native_timing_marker)
            and matrix["cloud_directory"] == str(CLOUD / f"{case.prefix}_timing_{marker}"), "Unexpected matrix namespace")
    version = "schema-2" if matrix["schema_version"] == 2 else matrix["policy"].get("version")
    policy, _ = registered_policy(version)
    require(version != registry.PHASE_M_POLICY or case.name in registry.PHASE_M_TIMING_CASES,
            "Phase M admission is restricted to Phase M timing cases")
    require(matrix["schema_version"] == 2 or policy.get("version") == version, "Missing versioned allocation policy")
    require(matrix["units"] == unit_contract(case, version) and matrix["policy"] == policy, "Unit freeze differs from registry")
    expected_resources = replay_resources(policy, include_mounts=matrix["schema_version"] >= 4)
    require(matrix["protocol"] == replay_protocol() and matrix["resources"] == expected_resources,
            "Matrix protocol or resources differ from registry")
    expected = [row for rank in range(case.world) for row in rank_commands(matrix["cloud_directory"], rank, case)]
    require(matrix["commands"] == expected and len({row["directory"] for row in expected}) == len(expected),
            "Matrix commands/counts/order differ from protocol")
    require(matrix["formal_simulator_inputs"] == [row["trace"] for row in expected if row["mode"] == "on"],
            "Formal simulator input membership changed")


def ordinary_capture(report, *, allow_fixture=False):
    where = f"rank {report.get('rank')} {report.get('timing_mode')} capture"
    from target_timing_cases import MEMORY_PURPOSE as PURPOSE
    require('memory_comparison' not in report and report.get('purpose') != PURPOSE,
            where+': memory pilot is not formal evidence')
    require('regime_screen' not in report and report.get('purpose') != 'non-acceptance-regime-screen',
            where+': regime screen is not ordinary timing evidence')
    require('budget_diagnostic' not in report, where+': budget diagnostic is not ordinary timing evidence')
    require('attention_replay' not in report, where+': report-only attention replay is not ordinary timing evidence')
    require(not report.get('operand_pilot') and report.get('formal_eligible') is not False,
            where+': operand pilot is not formal evidence')
    require(report.get('pilot_steps') is None, where+': pilot is not full-window timing evidence')
    require(allow_fixture or report.get('synthetic_fixture', False) is False, where+': synthetic fixture is not formal evidence')


def context_completion(binding):
    return {key: binding[key] for key in ('qualification_sha256', 'context_manifest_sha256', 'context_steps')}


def validate_context_completion(verdict, binding):
    witness = {k: verdict.get(k) for k in context_completion(binding)}
    require(isinstance(witness['context_steps'], list) and all(isinstance(step, dict) and
            type(step.get('ordinal')) is int and type(step.get('endpoints_consumed')) is int
            for step in witness['context_steps']) and witness == context_completion(binding), "Incomplete or foreign CP step inventory")
    actual = [[{k: item.get(k) for k in ("ordinal", "op", "members")} for item in step["collectives"]] for step in verdict["reductions"]]
    require(all(type(step.get('ordinal')) is int for step in verdict['reductions']) and
            all(type(item['ordinal']) is int and isinstance(item['members'], list) and
                all(type(member) is int for member in item['members']) for step in actual for item in step)
            and actual == binding['reductions'], "Timed reduction order, group or operation differs from qualification")
    return witness


def validate_capture(verdict, row, trace_lines, *, binding=None, allow_fixture=False, operand_task=None):
    ordinary_capture(verdict, allow_fixture=allow_fixture)
    where = f"rank {row['rank']} {row['mode']} capture"
    case = get_case(row.get("case", "dense"))
    rank, mode, expected = row["rank"], row["mode"], row["expected"]
    require(verdict["rank"] == rank and verdict["passed"] and verdict["execution_completed"], "Fake capture did not complete/pass")
    if case.configuration is not None:
        require(verdict.get("case") == case.name, "Fake timing report belongs to another case")
    if case.dense_te:
        from probe_target_model_constructors import check_recorded_attention
        check_recorded_attention(case, verdict)
    samples = verdict["samples"]
    require(len(samples) == case.steps, where+": incomplete full sample coverage (pilot or truncated window)")
    require(verdict["timing_mode"] == mode and verdict["warmup_steps"] == 5
            and verdict["recorded_steps"] == 15 and verdict["pipeline_receives"] == expected["pipeline_receives"],
            "Fake mode/window/receive count mismatch")
    require("comparison" not in verdict and "recorded_state_steps" not in verdict, "Unexpected audit instrumentation in timing mode")
    if case.family != "dense":
        expected_scope = "train_step" if case.deterministic_backward else None
        require(verdict["case"] == case.name and verdict["timing_deterministic_backward"] is case.deterministic_backward,
                "Qwen case/algorithm context mismatch")
        parallel = verdict["parallel_replay"]
        require(len(parallel) == 15 and [item["step"] for item in parallel] == list(range(15))
                and all(item["checks"] and all(check["local_input_exact"] and check["input_only_output_exact"] for check in item["checks"])
                        and item["deterministic_graph_scope"] == expected_scope for item in parallel), "Incomplete/non-exact Qwen parallel replay")
        require([item["ordinal"] for item in verdict["routing_steps"]] == list(range(5, 15)), "Missing measured routing provenance")
    reductions = verdict["reductions"]
    require(len(reductions) == 15 and [item["ordinal"] for item in reductions] == list(range(15)), "Incomplete strict reduction window")
    require(all(item["collectives"] and all(check["local_input_exact"] is True and check["output_exact"] is True
                for check in item["collectives"]) for item in reductions), "Non-exact native reduction input/output")
    context = {}
    if case.context_operands and not (allow_fixture and verdict.get('synthetic_fixture') is True and binding is None):
        from context_operands import report_identity
        report_identity(case, rank, verdict, binding)
        witness = validate_context_completion(verdict, binding)
        context = dict(context_completion=witness, trace_sha256=verdict['trace_sha256'])
    if case.overlap_grad_reduce:
        expected_layout = expected["ddp_bucket_layout"]
        layout_ids = sorted(json.dumps(item, sort_keys=True) for item in expected_layout)
        expected_bucket_events = len(layout_ids) if mode in ("on", "on_nvtx") else 0
        require(layout_ids and expected["ddp_grad_comm_per_measured_step"] == expected_bucket_events,
                "Native rank has no published DDP bucket layout")
        for step in reductions:
            observed = [item.get("ddp_bucket_metadata") for item in step["collectives"]
                        if item.get("ddp_bucket_metadata") is not None]
            require(sorted(json.dumps(item, sort_keys=True) for item in observed) == layout_ids,
                    "Fake replay reductions differ from the published DDP bucket layout")
    actual = validate_sample_records(case, rank, mode, expected, samples, trace_lines, 5, operand_task=operand_task)
    return {**context, "recorded_steps": len(samples), "measured_steps": sum(sample["measured"] for sample in samples),
            "coarse_records": sum(len(sample["commands"]) for sample in samples),
            "pp_records": sum(actual[name] for name in expected["pp_per_measured_step"]),
            "raw_records": sum(actual.values()), "pipeline_receives": verdict["pipeline_receives"],
            "strict_reductions": len(reductions), "trace_name_counts": dict(actual)}


TRACE_PARSER = ROOT / 'megatron-sim-engine/src/core/megatron_trace.py'


@lru_cache(maxsize=1)
def trace_parser():
    spec = importlib.util.spec_from_file_location('operand_cmd_fields', TRACE_PARSER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def parse_line(line):
        match = re.fullmatch(r'rank:(\d+):([a-z_]+\(.*\))', line.strip())
        require(match is not None, 'Invalid raw trace line')
        rank = int(match[1])
        name, fields = module.parse_megatron_cmd(match[2], rank)
        return rank, name, fields

    return parse_line


def pipeline_tensor(case, operand_task=None):
    if case.configuration is not None:
        args = training_arguments(case, None)
    elif case.family == 'dense':
        business = json.loads(operand_evidence(case, operand_task)['native_business'].read_bytes())
        args = training_arguments(case, business)
    else:
        # The legacy Qwen recorder takes its arguments from this qualified case table.
        configs = json.loads((ORIGINAL / 'target_qwen_configs_cpu_1115gk.json').read_bytes())
        args = next(row['arguments'] for row in configs['cases'] if row['case'] == case.name)

    def number(flag):
        return int(args[args.index(flag) + 1])

    shards = case.cp * (case.tp if '--sequence-parallel' in args else 1)
    length, remainder = divmod(number('--seq-length'), shards)
    require(not remainder, 'Pipeline sequence does not divide across parallel ranks')
    shape = [length, number('--micro-batch-size'), number('--hidden-size')]
    dtype = 'torch.bfloat16' if '--bf16' in args else 'torch.float16' if '--fp16' in args else 'torch.float32'
    return shape, dtype


def validate_pp_line(case, rank, line, tensor, batch):
    try:
        observed_rank, _, fields = trace_parser()(line)
    except ValueError as exc:
        raise ValueError(f'Invalid raw pipeline CMD: {exc}') from exc
    stage, duration = fields.get('stage_id'), fields.get('duration')
    shape, dtype = fields.get('input__shape'), fields.get('input__dtype')
    require(observed_rank == rank and type(stage) is int and rank in case.stage_ranks(stage) and
            _number(duration) and duration == 0 and fields.get('group_kind') == 'pp' and
            type(fields.get('batch_id')) is int and fields['batch_id'] == batch and
            isinstance(fields.get('cmd_uid'), str) and re.fullmatch(r'cmd-[0-9a-f]{12}', fields['cmd_uid']) and
            fields.get('mg_state') in ('warmup', 'steady', 'cooldown') and
            isinstance(shape, list) and shape and all(type(n) is int and n > 0 for n in shape) and
            (shape, dtype) == tensor and
            _number(fields.get('timestamp')) and fields['timestamp'] >= 0 and fields.get('sub_operations') == [],
            f'Invalid raw pipeline CMD for rank {rank}, expected batch {batch} and tensor {tensor}')
    return fields['cmd_uid']


def match_business_commands(sample, coarse):
    """Match full CMD lines (including UID and batch), operation and elapsed time, with multiplicity."""
    commands = sample['commands']
    require(all(_number(duration) and duration >= 0 for _, _, duration in coarse) and
            all(_number(c.get('duration_ms')) and c['duration_ms'] >= 0 for c in commands),
            'Invalid coarse timing duration')
    require(Counter(coarse) == Counter((c.get('trace'), c['name'], c['duration_ms']) for c in commands),
            'Trace commands do not match their exact business sample')


def validate_sample_records(case, rank, mode, expected, samples, trace_lines, warmups, *, operand_task=None):
    for ordinal, sample in enumerate(samples):
        require(sample["ordinal"] == ordinal and sample["measured"] is (ordinal >= warmups), "Measured sample membership changed")
        require((sample["forward_count"], sample["backward_count"], sample["optimizer_count"]) ==
                (case.microbatches, case.microbatches, 1), "Fake work counts changed")
        require("capture_error" not in sample, "CMD capture failed")
        counts = Counter(item["name"] for item in sample["commands"])
        require(counts == Counter(expected["coarse_per_measured_step"] if ordinal >= warmups else {}), "Per-step coarse command counts changed")
        require(all(_number(item.get("duration_ms")) and item["duration_ms"] >= 0
                    for item in sample["commands"]), "Invalid coarse timing duration")
        if case.overlap_grad_reduce:
            events = sample.get("gradient_bucket_events", [])
            event_count = expected["ddp_grad_comm_per_measured_step"] if ordinal >= warmups and mode in ("on", "on_nvtx") else 0
            require(len(events) == event_count, "Fake per-step DDP bucket event count changed")
            event_signatures = sorted((item["bucket_id"], item["bucket_offset"], item["bucket_numel"],
                item["bucket_numel_unpadded"], item["param_count"], item["grad_dtype"],
                item["group_ranks"]) for item in events)
            layout_signatures = sorted((item["bucket_id"], item["bucket_offset"], item["bucket_numel"],
                item["bucket_numel_unpadded"], item["param_count"], item["grad_dtype"],
                item["group_ranks"]) for item in expected["ddp_bucket_layout"])
            require(event_signatures == (layout_signatures if event_count else []),
                    "Fake timing bucket events differ from the native published layout")
            require(all(item["timing_domain"] == "metadata_only" and item["metadata_only"] is True
                        and item["status"] == "completed" for item in events),
                    "Fake DDP communication events must remain metadata-only")
    tensor = pipeline_tensor(case, operand_task) if expected['pp_per_measured_step'] else None
    per_step = expected['coarse_per_measured_step'] | expected['pp_per_measured_step']
    actual = Counter()
    first_batch = {}
    command_uids = [set() for _ in samples[warmups:]]
    coarse_steps = [[] for _ in command_uids]
    for line in trace_lines:
        if not line.strip():
            continue
        match = re.match(r"rank:(\d+):([a-z_]+)\(", line)
        require(match is not None and int(match.group(1)) == rank, "Invalid/wrong-rank raw trace")
        name = match[2]
        if name in per_step:
            if name in expected['pp_per_measured_step']:
                uid = validate_pp_line(case, rank, line, tensor, actual[name])
            else:
                _, _, fields = trace_parser()(line)
                batch, uid = fields.get('batch_id'), fields.get('cmd_uid')
                require(type(batch) is int and batch == first_batch.setdefault(name, batch) + actual[name],
                        'Invalid coarse command batch sequence')
                require(isinstance(uid, str) and uid, 'Missing raw coarse command UID')
            # The projection selects each operation's batches relative to its first measured batch.
            step = actual[name] // per_step[name]
            require(step < len(command_uids), 'Raw coarse/PP trace counts changed')
            require(uid not in command_uids[step], 'Duplicate command UID within measured step')
            command_uids[step].add(uid)
            if name in expected['coarse_per_measured_step']:
                coarse_steps[step].append((line, name, fields.get('duration')))
        actual[name] += 1
    wanted = Counter({name: n * (len(samples) - warmups) for name, n in per_step.items()})
    if case.overlap_grad_reduce:
        wanted['ddp_grad_comm'] = expected['ddp_grad_comm_records']
    require(actual == wanted, "Raw coarse/PP trace counts changed")
    for sample, coarse in zip(samples[warmups:], coarse_steps, strict=True):
        match_business_commands(sample, coarse)
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="dense")
    parser.add_argument("--marker")
    parser.add_argument("--native-marker")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    case = get_case(options.case)
    options.output = options.output or TASK / f"{case.prefix}_timing_plan_{options.marker or case.marker}.json"

    matrix = prepare_matrix(options.case, options.marker, options.native_marker)
    validate_matrix(matrix)
    from target_timing_admission import admission_lock, repository
    lock, directories = repository()
    prefix = f"{case.prefix}_timing_"
    marker = matrix["marker"]
    with admission_lock(lock):
        for directory in directories:
            require(not any(directory.glob(f"{prefix}*_{marker}.json")) and
                    not any(directory.glob(f"{prefix}*_{marker}_rank*.json")), "Marker already has replay evidence")
        write_json(options.output, matrix, exclusive=True)
    print(json.dumps({"matrix": str(options.output), "commands": len(matrix["commands"]), "source_count": len(matrix["source_sha256"]),
                      "status": matrix["status"]}, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
