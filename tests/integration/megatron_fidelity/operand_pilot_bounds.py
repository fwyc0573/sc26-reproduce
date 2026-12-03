"""Report a released two-step operand pilot; never writes an allocation policy or a formal receipt."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import target_dense_timing_matrix as timing
from operand_pilot_evidence import (
    CUDA_COMPAT_LIBRARY, CheckoutBinding, SealedJSON, SlotFiles, release_times, remember_projection, verify_cuda_compat_loader,
)
from target_dense_timing_matrix import PILOT_MODES, require
from target_timing_cases import (
    ALLOCATION_POLICY, IMAGE, REGISTERED_OPERAND_RECORDING_OWNERS, historical_cold2_report_sha256,
)
from operand_pilot_protocol import CASES, MODES, artifact_paths, command, header, pilot_case

H_DIR = Path(__file__).resolve().parent
STORE = ('initial', 'reduction', 'pipeline', 'cp')
VOLUME = Path('/mnt/codesign-exp/ycfeng')
NS = 1_000_000_000
LIMIT = 105
# SHA-256 of the raw op1128a.cold2 worker source map, before checkout paths are remapped.
COLD2_SOURCE_SHA256 = {
    'dense_te_cp1_s4096_pp4_det': 'c722ed45d0828e582ab67c08a079047ed0d1855de9130d774b235653004f91d9',
    'dense_te_cp2_s4096_pp4_det': '5e5a5cf50c52c1d377d27b96603bea1182fe91a80177b1ef626704985bd3e5d8',
}


def volume_snapshot():
    stat = os.statvfs(VOLUME)
    return dict(
        path=str(VOLUME),
        measured_at=datetime.now(timezone.utc).isoformat(),
        total_bytes=stat.f_blocks * stat.f_frsize,
        free_bytes=stat.f_bfree * stat.f_frsize,
        available_bytes=stat.f_bavail * stat.f_frsize,
    )


def ns_int(value, minimum=0):
    return type(value) is int and value >= minimum


def mbps(nbytes, ns):
    require(ns_int(nbytes, 1) and ns_int(ns, 1), 'Missing positive byte/time rate measurement')
    return nbytes * 1000 / ns  # decimal MB/s


def inputs(case, task=None):
    """Use the existing recorder/qualification chain; no bare business files or caller-supplied rates."""
    _, recording, _ = _recording_inputs(case, task or timing.TASK)
    return recording


def shared_pins(manifest, *, include_cuda_compat=False):
    """The target checkout and Python runtime shared by recorder, qualifier and worker."""
    roots = (timing.TARGET, Path(timing.PYTHON).parents[1])
    return {p: d for p, d in manifest.items() if (include_cuda_compat and p == str(CUDA_COMPAT_LIBRARY))
            or any(Path(p).is_relative_to(root) for root in roots)}


def recorded_cuda_compat_digest(manifest, *, historical=False):
    canonical = str(CUDA_COMPAT_LIBRARY)
    if canonical in manifest:
        return manifest[canonical]
    if historical:
        return manifest.get(str(CUDA_COMPAT_LIBRARY.with_name('libcuda.so.1')))
    return None


def _recording_inputs(case, task):
    from report_fit_screen_inputs import check_pilot_operands

    header(case)
    task = CheckoutBinding.task_directory(task)
    try:
        docs, hashes = check_pilot_operands(case.name, task, recording_marker=case.recording_marker)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        # The fit and wire readers also consume these receipts before owner authentication.
        raise ValueError(f'{case.name}: malformed recording or qualification receipt: {exc}') from exc
    for key in docs:
        require(
            type(docs[key].get('pilot_steps')) is int
            and docs[key]['pilot_steps'] == 2
            and docs[key].get('case', case.name if key == 'native_verified' else None) == case.name
            and not docs[key].get('synthetic_fixture'),
            f'{case.name}: foreign, formal or synthetic {key}',
        )
    native, recorder, qualified, cpu = (
        docs[k] for k in ('native_business', 'native_submission', 'qualification', 'qualification_submission')
    )
    checkout = CheckoutBinding.for_task(Path(recorder['receipt_path']).parent, task)
    release_times(case, recorder, case.world)
    cpu_time = release_times(case, cpu, 0)
    devices = native.get('worker_h800')
    require(
        recorder.get('attention_environment') == '0'
        and recorder.get('cloud_directory') == str(case.native_directory())
        and recorder.get('marker') == case.native_marker and cpu.get('marker') == case.operand_marker
        and cpu.get('cloud_directory') == str(case.qualification_directory())
        and cpu.get('native_directory') == qualified.get('native_directory') == str(case.native_directory())
        and qualified.get('passed') is True
        and qualified.get('execution_completed') is True
        and native.get('execution_completed') is True
        and native.get('qualified_native_operands') is True
        and native.get('source_hashes_unchanged') is True
        and qualified.get('steps') == 2
        and qualified.get('ranks') == case.world
        and isinstance(devices, list) and len(devices) == case.world
        and all(isinstance(d, str) and 'H800' in d for d in devices),
        'Missing deterministic released native H800 recording or CPU qualification',
    )
    from run_target_overlap_operands import capture_command
    from target_timing_cases import training_arguments
    rows = native.get('commands', [])
    frozen = recorder.get('commands', [])
    require(isinstance(rows, list) and isinstance(frozen, list) and len(rows) == len(frozen) == 1
            and isinstance(rows[0], dict), 'Missing single executed recorder command')
    row = rows[0]
    directory = str(case.native_directory())
    config_key = checkout.recorded_source(case.configuration)
    config = native['configuration_sha256']  # check_pilot_operands verified the active file before parsing.
    recorder_sources = recorder.get('source_sha256')
    cpu_sources = cpu.get('source_sha256')
    historical = case.recording_marker == 'op1128a'
    cuda_compat = not historical
    for manifest in (recorder_sources, cpu_sources):
        checkout.local_sources(manifest, allow_historical=historical, allow_cuda_compat=cuda_compat)
    require(not cuda_compat or str(CUDA_COMPAT_LIBRARY) in recorder_sources, 'Missing native CUDA compatibility pin')
    capture = [checkout.recorded_source(H_DIR / script) for script in ('run_target_overlap_operands.py', 'capture_target_native.py')]
    files = case.evidence(task)
    require(recorder_sources.get(config_key) == config and all(p in recorder_sources for p in capture)
            and all(any(Path(p).is_relative_to(base) for p in recorder_sources)
                    for base in (timing.TARGET, Path(timing.PYTHON).parents[1])),
            'Incomplete native recorder source freeze')
    require(cpu_sources.get(config_key) == config and all(cpu_sources.get(p) == recorder_sources[p] for p in capture)
            and checkout.recorded_source(H_DIR / 'run_target_dense_overlap_qualification.py') in cpu_sources
            and all(cpu_sources.get(checkout.recorded_receipt(files[k])) == hashes[k]
                    for k in ('native_business', 'native_submission', 'native_verified')),
            'Incomplete or changed qualification source freeze')
    qualifier = checkout.recorded_source(H_DIR / f'qualify_target_{case.family}_operands.py')
    require(qualifier in cpu_sources, f'Missing qualification program in CPU source freeze: {qualifier}')
    require(shared_pins(cpu_sources, include_cuda_compat=cuda_compat) ==
            shared_pins(recorder_sources, include_cuda_compat=cuda_compat),
            'Qualification target/runtime pins differ from native recorder source freeze')
    expected_command = checkout.command(capture_command(case, timing.TARGET, directory))
    fields = {'case', 'world_size', 'steps', 'microbatches', 'directory', 'command', 'training_arguments'}
    require(isinstance(frozen[0], dict) and fields <= frozen[0].keys()
            and type(row.get('returncode')) is int and row['returncode'] == 0 and row.get('case') == case.name and row.get('steps') == 2
            and row.get('world_size') == case.world and row.get('microbatches') == case.microbatches
            and row.get('directory') == directory and row.get('command') == expected_command
            and all(row.get(k) == v for k, v in frozen[0].items())
            and row.get('training_arguments') == training_arguments(case, None),
            'Recording command or frozen two-step configuration mismatch')
    training_arguments(case, native)
    expected_owner = REGISTERED_OPERAND_RECORDING_OWNERS.get((case.name, case.recording_marker))
    require(expected_owner is not None, f'Unregistered operand recording owner: {case.name}/{case.recording_marker}')
    require(hashes['qualification_submission'] == expected_owner,
            f'{case.name}/{case.recording_marker}: qualification_submission SHA-256 differs from registered owner')
    return checkout, (native, qualified, hashes, cpu_time), recorder_sources


def store_report(case, native, qualified=None):
    require(
        isinstance(native, dict) and native.get('case') == case.name and native.get('pilot_steps') == 2
        and isinstance(native.get('attention_setting'), dict) and native['attention_setting'].get('environment') == '0',
        'Foreign store measurement',
    )
    ranks, capacity = native.get('ranks'), native.get('volume_snapshot')
    require(
        isinstance(capacity, dict) and isinstance(ranks, list) and all(
            isinstance(r, dict) and isinstance(r.get('operand_writes'), dict) and 'model_stage' in r for r in ranks
        ),
        f'{case.name}: missing measured two-step capacity, writer or stage evidence',
    )
    from target_timing_cases import check_operand_identity
    header(case)
    check_operand_identity(case, native, qualified or {})
    require(
        capacity.get('path') == str(VOLUME)
        and capacity.get('measured_at')
        and all(ns_int(capacity.get(k)) for k in ('total_bytes', 'free_bytes', 'available_bytes'))
        and 0 <= capacity['available_bytes'] <= capacity['free_bytes'] <= capacity['total_bytes'] > 0,
        'Invalid cloud capacity snapshot',
    )
    require(len(ranks) == case.world and all(ns_int(r.get('rank')) and r['rank'] == i for i, r in enumerate(ranks)),
            'Incomplete measured store ranks')
    sizes = {s: dict.fromkeys(STORE, 0) for s in ('pilot', 'projected')}
    if case.context_operands:
        from context_operands import protocol, expected_sends, send_inventory
        spec = protocol(case)
        qualified_rows = (qualified or {}).get('context_writer_inventory', [])
        require(isinstance(qualified_rows, list) and len(qualified_rows) == case.world
                and all(isinstance(r, list) and len(r) == 2 for r in qualified_rows),
                'Missing qualified CP writer inventory')
    rates = []
    for row in ranks:
        steps = row.get('steps')
        require(isinstance(steps, list) and len(steps) == 2 and all(
            isinstance(s, dict) and ns_int(s.get('ordinal')) and s['ordinal'] == i for i, s in enumerate(steps)
        ), 'Incomplete writer window')
        extents = [s.get('operand_file_bytes') for s in steps]
        require(all(isinstance(e, dict) for e in extents), 'Missing operand extents')
        state = row.get('initial_state')
        require(isinstance(state, dict) and ns_int(state.get('bytes'), 1), 'Missing initial checkpoint')
        initial = state['bytes']
        writes = row['operand_writes']
        ns = 0
        for kind in STORE:
            if kind == 'initial':
                pilot = projected = initial
            else:
                a, b = (e.get(kind) for e in extents)
                require(all(ns_int(v, int(kind != 'cp' or case.cp > 1)) for v in (a, b)), 'Invalid operand extent')
                pilot, projected = a + b, a + 14 * b  # first iteration may contain extra setup collectives
            for window, n in (('pilot', pilot), ('projected', projected)):
                sizes[window][kind] += n
            if kind == 'cp':
                if case.cp == 1:
                    require(pilot == 0, 'Unexpected CP1 send extents')
                    continue
                for s in steps:
                    w = s.get('context_writer')
                    counts = send_inventory(expected_sends(spec, row['rank'], s['ordinal']))
                    require(
                        qualified_rows[row['rank']][s['ordinal']] == counts and isinstance(w, dict)
                        and all(w.get(k) == v for k, v in counts.items()) and w.get('bytes') == s['operand_file_bytes']['cp']
                        and all(type(w.get(k)) in (int, float) and math.isfinite(w[k]) for k in ('write_seconds', 'step_seconds'))
                        and 0 < w['write_seconds'] <= w['step_seconds'],
                        'CP store/writer mismatch',
                    )
                    ns += round(w['write_seconds'] * NS)
            else:
                w = writes.get('reductions' if kind == 'reduction' else kind)
                require(isinstance(w, dict) and w.get('bytes') == pilot and ns_int(w.get('ns'), 1), f'{kind} store/writer mismatch')
                ns += w['ns']
        n = initial + sum(sum(e[k] for k in STORE[1:]) for e in extents)
        rates.append(dict(rank=row['rank'], bytes=n, write_ns=ns, writer_MBps=mbps(n, ns)))

    def totals(v):
        return dict(
            by_operand=v,
            bytes=sum(v.values()),
            sequence_independent_bytes=v['initial'] + v['reduction'],
            sequence_dependent_bytes=v['pipeline'] + v['cp'],
        )

    return dict(
        capacity=capacity,
        pilot=totals(sizes['pilot']),
        projected=totals(sizes['projected']),
        writers=rates,
        writer_MBps=mbps(sum(r['bytes'] for r in rates), sum(r['write_ns'] for r in rates)),
        basis='Operand file extents; initial once, step 0 once, step 1 fourteen times. Writer MB/s is bytes per summed rank write-second.',
    )


def read_cost(case, owner_path, inputs_sha, source_cache, qualified, sealed_only, files, checkout):
    owner = files.owner.value
    require(owner.get('receipt_path') == str(owner_path), 'Wrong pilot owner path')
    observed = released_cost(case, owner, inputs_sha, source_cache, qualified=qualified, sealed_only=sealed_only,
                             plan_record=files.plan, measurement_record=files.measurement, checkout=checkout)
    observed['owner'] = dict(path=str(owner_path), sha256=files.owner.digest,
                             measurement_sha256=owner['measurement_sha256'])
    observed['registration_bytes'] = sum(record.size for record in files)
    observed['evidence'] = f'{owner_path}#{files.owner.digest} / measurement {files.measurement.digest}'
    return observed


def verify_worker_sources(case, sources, inputs_sha, checkout, *, worker_marker, native_pins=None, sealed_only=False):
    from submit_operand_pilot_modes import pilot_sources
    files = case.evidence(checkout.local_task)
    historical = case.recording_marker == 'op1128a'
    historical_cold2 = False
    if sealed_only and historical and worker_marker == 'cold2':
        raw = json.dumps(sources, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        historical_cold2 = hashlib.sha256(raw).hexdigest() == COLD2_SOURCE_SHA256.get(case.name)
    if not sealed_only:
        verify_cuda_compat_loader()
    local_sources = checkout.local_sources(sources, allow_cuda_compat=not historical_cold2)
    if native_pins is None:
        recorder = SealedJSON.read(checkout.local_receipt(checkout.local_task, files['native_submission']))
        require(recorder.digest == inputs_sha['native_submission'], 'Changed allocation input receipt')
        native_pins = recorder.value['source_sha256']
    shared = (timing.TARGET, Path(timing.PYTHON).parents[1])

    require(all(any(Path(p).is_relative_to(base) for p in native_pins) for base in shared) and
            shared_pins(local_sources) == shared_pins(native_pins) and
            # The exact sealed cold2 inventory describes the historical producer, not
            # imports subsequently added to this reader. New producers need the live closure.
            (historical_cold2 or all(str(p) in local_sources for p in pilot_sources(case))) and
            local_sources.get(str(case.configuration)) == native_pins.get(checkout.recorded_source(case.configuration)) and
            all(local_sources.get(str(files[k])) == digest for k, digest in inputs_sha.items()),
            'Incomplete or changed cold worker source freeze')
    for path in map(Path, local_sources):
        if path.is_relative_to(checkout.local_root) and path.parent != checkout.local_task:
            timing._checked_local_source(path)
    if not historical_cold2:
        digest = recorded_cuda_compat_digest(native_pins, historical=historical)
        require(digest is not None and str(CUDA_COMPAT_LIBRARY) in local_sources, 'Missing worker CUDA compatibility pin')
        require(local_sources[str(CUDA_COMPAT_LIBRARY)] == digest, 'Incomplete or changed cold worker source freeze')
    require(sealed_only or all(timing.verify_hashes(local_sources).values()), 'Incomplete or changed cold worker source freeze')


def released_cost(case, owner, inputs_sha, source_cache=None, *, qualified=None, sealed_only=False,
                  plan_record=None, measurement_record=None, checkout=None):
    times = release_times(case, owner, 1)
    if checkout is None:
        checkout = CheckoutBinding.for_task(Path(owner['receipt_path']).parent, timing.TASK)
    plan_record = plan_record or SealedJSON.read(checkout.receipt(owner['matrix']))
    plan = plan_record.value
    cloud = Path(plan['cloud_directory'])
    child = command(case, plan['rank'], plan['slot'], cloud, task=checkout.local_task)
    require(
        plan_record.digest == owner['matrix_sha256']
        and all(owner.get(k) == v for k, v in plan.items())
        and cloud.parent == timing.CLOUD
        and plan['child'] == checkout.command(child, receipts=(case.evidence(checkout.local_task)['qualification'],))
        and plan['inputs_sha256'] == inputs_sha
        and plan['policy'] == ALLOCATION_POLICY
        and plan['resources'] == timing.replay_resources(ALLOCATION_POLICY),
        'Changed or foreign cold singleton plan',
    )
    sources = plan.get('source_sha256')
    require(isinstance(sources, dict) and sources and plan.get('local_report') == owner['local_report']
            and plan.get('plan_path') == owner['matrix'] and plan.get('receipt_path') == owner['receipt_path'],
            'Missing frozen pilot source or report paths')
    if source_cache is not None and 'sources' in source_cache:
        require(plan['marker'] == source_cache['marker'], 'Cold slots used mixed runs')
        require(sources == source_cache['sources'], 'Cold slots used different source manifests')
    else:
        verify_worker_sources(case, sources, inputs_sha, checkout, worker_marker=plan['marker'], sealed_only=sealed_only,
                              native_pins=source_cache.get('native_pins') if source_cache is not None else None)
        if source_cache is not None:
            source_cache.update(sources=sources, marker=plan['marker'])
    measurement_record = measurement_record or SealedJSON.read(checkout.receipt(owner['local_report']))
    digest = measurement_record.digest
    require(owner['measurement_sha256'] == digest, 'Cold worker measurement changed after release')
    result = measurement_record.value
    require(
        not any(r.get('synthetic_fixture') for r in (plan, owner, result))
        and all(owner.get(k) == v and result.get(k) == v for k, v in header(case).items())
        and result.get('CUDA_DEVICE_MAX_CONNECTIONS') == '1'
        and result['plan_sha256'] == owner['matrix_sha256']
        and result['inputs_sha256'] == owner['inputs_sha256'] == inputs_sha
        and result['rank'] == owner['rank']
        and result['slot'] == owner['slot']
        and result['node'] == times['node']
        and result['replica'] == times['replica']
        and result['job'] == owner['name']
        and result['execution_completed'] is True
        and result['placement']['node'] == times['node'],
        'Cold worker does not match the released case, operands, device, slot or owner',
    )
    from target_timing_release import check_placement

    check_placement(result['placement'], plan)
    mode, rank = result['slot'], result['rank']
    require(mode in MODES and type(rank) is int and rank in range(case.world), 'Unknown pilot probe slot')
    actual = PILOT_MODES.get(mode, mode)
    worker = result['worker_cost']
    artifacts = result['artifacts']
    expected = artifact_paths(rank, mode, cloud)
    require(
        artifacts.keys() == worker['artifact_file_bytes'].keys() == expected.keys()
        and all(
            artifacts[k]['path'] == str(p)
            and re.fullmatch('[a-f0-9]{64}', artifacts[k]['sha256'])
            and ns_int(worker['artifact_file_bytes'][k], int(k != 'log'))
            for k, p in expected.items()
        )
        and re.fullmatch('[a-f0-9]{64}', result['initial_sha256']),
        'Incomplete cold worker artifact inventory',
    )
    child_raw = result['child_cost_json'].encode()
    child = json.loads(child_raw)
    from target_timing_cases import check_operand_identity
    check_operand_identity(case, plan, owner, result, worker, child)
    require(
        not any(r.get('synthetic_fixture') for r in (worker, child))
        and hashlib.sha256(child_raw).hexdigest() == worker['child_sha256']
        and worker['schema'] == 'dense-replay-worker-cost-v1'
        and child['schema'] == 'dense-replay-cost-v1'
        and all(
            d.get('case') == case.name
            and d['rank'] == rank
            and d['mode'] == actual
            and d.get('pilot_steps') == 2
            and d.get('formal_eligible') is False
            for d in (child, worker)
        )
        and result['attention_setting'] == child['attention_setting']
        and result['qualification_sha256'] == inputs_sha['qualification']
        and child['warmups'] == child['measured_steps'] == int(mode != 'strict'),
        'Unbound or foreign pilot worker cost',
    )
    from replay_costs import CHILD
    child_path = cloud / 'samples' / CHILD
    require(worker.get('child_path') == str(child_path), 'Foreign child cost path')
    # As in MatrixRelease, an available cloud mount makes every artifact mandatory.
    mounted = not sealed_only and (timing.CLOUD.is_dir() or cloud.exists())
    for k, p in expected.items():
        if not sealed_only and (mounted or p.exists()):
            require(p.is_file() and p.stat().st_size == worker['artifact_file_bytes'][k]
                    and timing.sha256(p) == artifacts[k]['sha256'], f'Missing or changed pilot artifact: {p}')
    if mounted:
        require(child_path.is_file() and child_path.read_bytes() == child_raw and
                json.loads((cloud / 'worker-replay-cost.json').read_bytes()) == worker and
                json.loads((cloud / 'business.json').read_bytes()) ==
                {k: v for k, v in result.items() if k not in ('worker_cost', 'child_cost_json')},
                'Published cold cost or measurement differs from producer bytes')
    from probe_target_model_constructors import check_attention

    check_attention(case, result['attention_setting'])
    wall = worker['exclusive_wall_ns']
    require(
        set(wall)
        == {
            'worker_setup',
            'process_launch',
            'child',
            'process_exit_and_profile_flush',
            'worker_artifact_validation',
            'worker_publication',
        }
        and all(ns_int(v) for v in wall.values())
        and sum(wall.values()) == worker['elapsed_ns']
        and worker['published_bytes'] > 0
        and child['elapsed_ns'] == wall['child'] == child['end_monotonic_ns'] - child['start_monotonic_ns']
        and all(ns_int(v) for v in child['exclusive_wall_ns'].values())
        and ns_int(child['residual_ns'])
        and sum(child['exclusive_wall_ns'].values()) + child['residual_ns'] == child['elapsed_ns'],
        'Invalid cold cost brackets',
    )
    rows = child['step_costs']
    require([s['ordinal'] for s in rows] == [0, 1], 'Incomplete pilot step costs')
    observations = []
    for i, s in enumerate(rows):
        counts, duration = s['read_bytes'], s['read_ns']
        require(
            counts.keys() == duration.keys() == set(STORE)
            and ns_int(s['compute_ns'], 1)
            and all(
                ns_int(counts[k]) and ns_int(duration[k]) and bool(counts[k]) == bool(duration[k]) for k in STORE
            )
            and bool(counts['initial']) == (i == 0)
            and bool(counts['cp']) == (case.cp > 1)
            and all(counts[k] > 0 for k in ('reduction', 'pipeline')),
            'Incomplete step reader/compute measurement',
        )
        observations.append(dict(**s, reader_MBps=mbps(sum(counts.values()), sum(duration.values()))))
    require(
        all(
            sum(s['read_ns'][k] for s in rows) == child['exclusive_wall_ns'].get(k, 0)
            and sum(s['read_bytes'][k] for s in rows) == child['bytes'].get(k, {}).get('bytes', 0)
            for k in STORE
        )
        and sum(s['compute_ns'] for s in rows) >= child['exclusive_wall_ns']['step_other'],
        'Step costs disagree with exclusive child totals',
    )
    start, stop = child['start_monotonic_ns'], child['end_monotonic_ns']
    setup, gap, final = (child.get(k) for k in ('setup_ns', 'interstep_transition_ns', 'post_final_step_ns'))
    require(all(ns_int(v) for v in (setup, gap, final)) and
            rows[0]['start_monotonic_ns'] - start == setup and
            rows[1]['start_monotonic_ns'] - rows[0]['end_monotonic_ns'] == gap and
            stop - rows[1]['end_monotonic_ns'] == final and
            all(s['end_monotonic_ns'] - s['start_monotonic_ns'] == s['compute_ns'] + sum(s['read_ns'].values())
                for s in rows), 'Step clocks do not partition child elapsed')
    meta = child.get('metadata_files', {})
    meta_ns = child.get('metadata_ns')
    worker_meta = result.get('input_verification_ns')
    require(meta and all(ns_int(b, 1) for b in meta.values()) and ns_int(meta_ns, 1) and meta_ns <= setup
            and child['exclusive_wall_ns'].get('source.verify') == meta_ns and ns_int(worker_meta, 1),
            'Missing size-dependent verification measurement')
    formal = child.get('formal_instrumentation')
    if case.context_operands:
        from replay_costs import check_pilot_instrumentation
        if qualified is None:
            path = case.evidence(checkout.local_task)['qualification']
            cert = path.read_bytes()
            require(hashlib.sha256(cert).hexdigest() == inputs_sha['qualification'], 'Foreign pilot qualification')
            qualified = json.loads(cert)
        check_pilot_instrumentation(case, rank, actual, formal, qualified, rows)
    dep = result.get('strict_dependency')
    if mode == 'strict':
        require(dep is None, 'Unexpected strict dependency')
    else:
        require(isinstance(dep, dict) and dep.get('owner') == plan.get('strict_owner') and
                dep.get('initial_sha256') == result['initial_sha256'] and ns_int(dep.get('elapsed_ns'), 1),
                'Missing timed strict dependency validation')
    require(worker_meta + (dep['elapsed_ns'] if dep else 0) <= wall['worker_setup'], 'Overlapping worker setup')
    # The platform timestamps are truncated to seconds. Include the full final second.
    lifecycle = round((times['allocation_seconds'] + 1) * NS)
    require(
        ns_int(setup, 1) and lifecycle >= worker['elapsed_ns'],
        'Pilot clocks do not enclose the measured work',
    )
    flush = wall['process_exit_and_profile_flush']
    profile_bytes = worker['artifact_file_bytes'].get('profile', 0)
    require((profile_bytes > 0) == (actual in ('nvtx', 'on_nvtx')), 'Missing or unexpected Nsight artifact')
    return dict(
        rank=rank,
        mode=mode,
        evidence=digest,
        initial_sha256=result['initial_sha256'],
        step_costs=observations,
        fixed_ns=lifecycle
        - worker['elapsed_ns']
        + wall['worker_setup']
        + wall['process_launch']
        + setup - meta_ns - worker_meta - (dep['elapsed_ns'] if dep else 0),
        interstep_transition_ns=gap, post_final_step_ns=final,
        metadata_files=meta, json_verification=child.get('json_verification', {}), metadata_ns=meta_ns, worker_metadata_ns=worker_meta, dependency=dep,
        artifact_bytes=worker['artifact_file_bytes'], job=owner['name'], uid=owner['source_release_evidence']['uid'],
        replica=times['replica'], marker=plan['marker'],
        exit_flush_ns=flush,
        publication_ns=wall['worker_artifact_validation'] + wall['worker_publication'],
        flush_MBps=mbps(profile_bytes, flush) if profile_bytes else None,
        placement=result['placement'],
        worker_brackets_ns=wall,
        allocation_upper_ns=lifecycle,
    )


def read_volumes(case, native, qualified):
    """Replay loads the local reduction AND each qualified peer's specific archive."""
    ranks = native['ranks']
    result = [[dict(step['operand_file_bytes'], reduction=0) for step in row['steps']] for row in ranks]
    visited = set()
    for group in qualified['reductions']:
        i, members = group['step'], group['members']
        require(
            i in (0, 1)
            and members
            and len(members) == len(set(members))
            and group['original_inputs_exact'] is True
            and group['completed_outputs_exact'] is True,
            'Unqualified reduction membership',
        )
        size = 0
        for r, index in zip(members, group['peer_ordinals'], strict=True):
            require(
                type(r) is int and r in range(case.world) and ns_int(index) and (r, i, index) not in visited,
                'Invalid qualified peer ordinal',
            )
            visited.add((r, i, index))
            size += ranks[r]['steps'][i]['reduction_operand_bytes'][index]
        for r in members:
            result[r][i]['reduction'] += size
    for r, row in enumerate(ranks):
        for i, s in enumerate(row['steps']):
            extents = s['reduction_operand_bytes']
            require(
                len(extents) == s['reductions']
                and all(ns_int(b, 1) and (r, i, j) in visited for j, b in enumerate(extents))
                and sum(extents) == s['operand_file_bytes']['reduction'],
                'Incomplete qualified reduction extents',
            )
    return result


def workload(case, native, qualified, volumes_by_rank, rank):
    row = native['ranks'][rank]
    # Compare group multiplicity, operand shapes and operators, before comparing the CP branch and defined-send workload.
    reductions = sorted(
        (r['step'], len(r['members']), r['op'], r['dtype'], tuple(r['shape']))
        for r in qualified['reductions']
        if rank in r['members']
    )
    require(reductions and {r[0] for r in reductions} == {0, 1}, 'Missing qualified stage workload')
    shape = (row['model_stage'], case.pipeline_receives_per_step(rank), reductions)
    loads = [row['initial_state']['bytes'], *(s[k] for s in volumes_by_rank[rank] for k in STORE[1:])]
    if case.context_operands:
        from context_operands import protocol, expected_sends
        spec = protocol(case)
        sends = expected_sends(spec, rank, 0)
        branches = tuple((ep['pass'], ep['round'], ep['role'], spec.partial(ep)) for ep in sends)
        defined = sum(ep['payload_bytes'] // (2 if spec.partial(ep) else 1) for ep in sends)
        shape += (rank % case.cp, branches)
        loads.append(defined)
    return shape, loads


def analyze(case, owners, task=None, *, sealed_only=False, preloaded=None):
    checkout, recording, native_pins = _recording_inputs(case, task or timing.TASK)
    return _analyze(case, owners, checkout, recording, native_pins=native_pins, sealed_only=sealed_only, preloaded=preloaded)


def _analyze(case, owners, checkout, recording, *, native_pins, sealed_only, preloaded):
    native, qualified, hashes, cpu = recording
    store = store_report(case, native, qualified)
    source_cache = {'native_pins': native_pins}
    observations = []
    for owner in owners:
        owner = Path(owner)
        path = checkout.local_receipt(checkout.local_task, checkout.task_directory(owner.parent) / owner.name)
        identity = checkout.recorded_receipt(path)
        files = preloaded[path] if preloaded is not None else SlotFiles.read(identity, checkout)
        observations.append(read_cost(case, identity, hashes, source_cache, qualified, sealed_only, files, checkout))
    costs = {(o['rank'], o['mode']): o for o in observations}
    require(observations and len(costs) == len(observations), 'Missing or duplicate cold worker slot')
    require(all(len({o[k] for o in observations if o[k]}) == len(observations) for k in ('uid', 'job', 'replica'))
            and len({o['marker'] for o in observations}) == 1, 'Reused cold worker identity or mixed runs')
    measured = {r for r, m in costs}
    require(all((r, m) in costs for r in measured for m in MODES), 'Incomplete cold singleton mode set')
    require(
        all(len({costs[r, m]['initial_sha256'] for m in MODES}) == 1 for r in measured),
        'Cold mode probes used different initial checkpoints',
    )
    # Use the slowest effective reader across modes, ranks, ordinals AND operand kinds;
    # never apply another case's rate. Include initial restore/verification exactly once.
    reader = min(
        (
            dict(
                MBps=mbps(s['read_bytes'][k], s['read_ns'][k]),
                rank=o['rank'],
                mode=o['mode'],
                step=s['ordinal'],
                operand=k,
                bytes=s['read_bytes'][k],
                ns=s['read_ns'][k],
                evidence=o['evidence'],
            )
            for o in observations
            for s in o['step_costs']
            for k in STORE
            if s['read_bytes'][k]
        ),
        key=lambda r: (r['MBps'], r['rank'], r['mode'], r['step'], r['operand']),
    )
    slowest = reader['MBps']
    bounds, unsplit, roles, proposals, blockers = {}, {}, {}, {}, {}
    volumes_by_rank = read_volumes(case, native, qualified)
    roles_by_rank = [workload(case, native, qualified, volumes_by_rank, r) for r in range(case.world)]
    for rank in range(case.world):
        group = case.stage_ranks(rank // case.cp)
        shape, volumes = roles_by_rank[rank]
        candidates = sorted(set(group) & measured)
        if rank in measured:
            candidates = [rank]
        rep = next(
            (
                r
                for r in candidates
                if roles_by_rank[r][0] == shape and all(a >= b for a, b in zip(roles_by_rank[r][1], volumes))
            ),
            None,
        )
        require(
            rep is not None, f'rank {rank}: measure a matching or heavier representative on its pipeline stage'
        )
        roles[str(rank)] = dict(representative=rep, stage=rank // case.cp, cp_position=rank % case.cp,
                                defined_send_bytes_per_step=volumes[-1] if case.context_operands else 0,
                                justification='Same stage and CP position; directly measured all five modes.')
        components = {}
        for mode in MODES:
            o = costs[rep, mode]
            first, second = o['step_costs']
            require(
                first['read_bytes']['initial'] == native['ranks'][rep]['initial_state']['bytes'],
                'Wrong initial reader extent',
            )
            for s, expected in zip((first, second), volumes_by_rank[rep]):
                n = s['read_bytes']
                require(
                    n['pipeline'] == expected['pipeline']
                    and n['cp'] == expected['cp'] * (1 + (mode == 'strict'))
                    and n['reduction'] == expected['reduction'],
                    'Replay reads do not cover the recorded operand classes',
                )
            # Keep archive bytes (including remote reductions) distinct from local store size.
            projected = {k: first['read_bytes'][k] + 14 * second['read_bytes'][k] for k in STORE}
            scale = 7.5 if mode == 'strict' else 10  # 2 -> 15 total; 1 -> 10 measured/profiled steps
            files = case.evidence(checkout.local_task)
            audit = native['ranks'][rep]
            metadata = {checkout.recorded_receipt(files['qualification']): files['qualification'].stat().st_size,
                        str(case.native_directory() / 'business.json'): files['native_business'].stat().st_size,
                        audit['report']: audit['audit_bytes']}
            owner_key = checkout.recorded_receipt(files['qualification_submission'])
            expected_sizes = {**metadata, owner_key: files['qualification_submission'].stat().st_size}
            require(audit['report'] == str(case.native_directory() / f'samples/audit/rank{rep}.json') and
                    o['metadata_files'] == expected_sizes,
                    'Missing qualification, business or rank audit verification bytes')
            verified = o['json_verification']
            digests = (hashes['qualification'], hashes['native_business'], audit['report_sha256'])
            require(verified.keys() == metadata.keys() and all(verified[p]['bytes'] == n and
                    verified[p]['sha256'] == digest and ns_int(verified[p]['elapsed_ns'], 1)
                    for (p, n), digest in zip(metadata.items(), digests)) and
                    sum(v['elapsed_ns'] for v in verified.values()) <= o['metadata_ns'],
                    'Missing digest-bound metadata parse/hash measurements')
            metadata_bytes = 15 * sum(o['metadata_files'].values())
            # Formal unit_contract also reopens the small, already-sized pilot release records
            # for every registered slot. Charge a hash/parse pass even for a split singleton.
            registration_bytes = sum(w['registration_bytes'] for w in observations)
            metadata_rate = min(slowest, *(mbps(sum(w['metadata_files'].values()), w['metadata_ns']) for w in observations))
            metadata_s = ((metadata_bytes + registration_bytes) / (metadata_rate * 1e6)
                          + 15 * (o['metadata_ns'] + o['worker_metadata_ns']) / NS)
            dependency_s = 0
            if mode != 'strict':
                dep = o['dependency']
                strict = costs[rep, 'strict']
                require((dep['owner'], dep['owner_sha256'], dep['measurement_sha256']) ==
                        tuple(strict['owner'][k] for k in ('path', 'sha256', 'measurement_sha256')) and
                        dep['file_bytes'] == {k: strict['artifact_bytes'][k] for k in ('business', 'audit', 'log')},
                        'Timed worker reopened a different strict dependency')
                # Formal check_unit hashes the artifacts then reopens business and audit for strict_verdict.
                dependency_bytes = 15 * (sum(dep['file_bytes'].values()) + sum(dep['file_bytes'][k] for k in ('business', 'audit')))
                dependency_s = dependency_bytes / (slowest * 1e6) + 15 * dep['elapsed_ns'] / NS
            parts = [
                ('allocation_startup_model_init', o['fixed_ns'] / NS),
                *[(f'{k}_read', projected[k] / (slowest * 1e6)) for k in STORE],
                ('compute_and_live_checks', 15 * max(first['compute_ns'], second['compute_ns']) / NS),
                ('metadata_verification', metadata_s),
                ('strict_dependency', dependency_s),
                ('interstep_transitions', 14 * o['interstep_transition_ns'] / NS),
                ('post_final_step', 15 * o['post_final_step_ns'] / NS),
                ('exit_and_profile_flush', scale * o['exit_flush_ns'] / NS),
                ('validation_publication', scale * o['publication_ns'] / NS),
            ]
            components[mode] = [
                dict(mode=mode, component=k, minutes=t / 60, evidence=o['evidence']) for k, t in parts
            ]
            for part in components[mode]:
                if part['component'] == 'metadata_verification':
                    part.update(projected_bytes=metadata_bytes, registration_bytes=registration_bytes, reader_MBps=metadata_rate)
                if part['component'] == 'strict_dependency' and mode != 'strict':
                    part.update(projected_bytes=dependency_bytes, reader=reader, strict_owner=dep['owner_sha256'])
                if part['component'].endswith('_read'):
                    part.update(projected_bytes=projected[part['component'].removesuffix('_read')], reader=reader)

        def bound(modes):
            parts = [p for m in modes for p in components[m]]
            parts.append(dict(mode="unit", component=timing.UNIT_BOUND_COMPONENT,
                              minutes=timing.REPLICA_IDENTITY_WAIT_SECONDS / 60,
                              evidence="Formal worker replica identity publication timeout"))
            return dict(
                case=case.name,
                source=dict(**case.recording_identity, case=case.name, rank=rep, pilot_steps=2, owners={m: costs[rep, m]['owner'] for m in modes}),
                upper_elapsed_minutes=math.fsum(p['minutes'] for p in parts),
                components=parts,
            )

        for unit in ('strict', 'rep0', 'rep1', 'rep2'):
            key = f'rank{rank}/{unit}'
            modes = ['strict'] if unit == 'strict' else list(PILOT_MODES)
            full = unsplit[key] = bound(modes)
            if full['upper_elapsed_minutes'] <= LIMIT:
                bounds[key] = full
                continue
            if any(bound([m])['upper_elapsed_minutes'] > LIMIT for m in modes):
                blockers[key] = 'Singleton exceeds 105 min; no admissible mode partition'
                continue
            reason = dict(
                unsplit_upper_elapsed_minutes=full['upper_elapsed_minutes'],
                slowest_reader_MBps=slowest,
                profile_flush_MBps={m: costs[rep, m]['flush_MBps'] for m in modes if costs[rep, m]['flush_MBps']},
                reader_evidence=reader,
                evidence='; '.join(costs[rep, m]['evidence'] for m in modes),
            )
            groups = [[]]
            for m in modes:
                if bound(groups[-1] + [m])['upper_elapsed_minutes'] > LIMIT:
                    groups.append([])
                groups[-1].append(m)
            proposals[key] = groups
            for i, g in enumerate(groups):
                bounds[f'{key}_part{i}'] = dict(bound(g), members=g, split_reason=reason)
    allocation = None if blockers else bounds
    remember_projection(case, observations, hashes, blockers, allocation, checkout)
    return dict(
        **header(case),
        inputs_sha256=hashes,
        store=store,
        qualification=cpu,
        slowest_reader_MBps=slowest,
        reader=reader,
        workers=observations,
        role_equivalence=roles,
        unsplit_bounds=unsplit,
        split_proposals=proposals,
        blockers=blockers,
        allocation_v1=allocation,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, choices=CASES)
    parser.add_argument('--recording-marker', required=True)
    parser.add_argument('owners', nargs='+', type=Path, help='Released operand-pilot mode submission receipts')
    args = parser.parse_args()
    case = pilot_case(args.case, args.recording_marker)
    # Only the registered cold2 slot set predates the live worker CUDA pin. Authenticate
    # its reconstruction against the archive pin even after the active policy changes.
    cold2 = {f'{case.prefix}_operand_pilot2_op1128a.cold2_rank{rank}_{mode}_submission.json'
             for rank in range(case.world) for mode in MODES}
    sealed = case.recording_marker == 'op1128a' and {p.name for p in args.owners} == cold2
    owners = sorted(args.owners, key=lambda p: p.name) if sealed else args.owners
    report = analyze(case, owners, sealed_only=sealed)
    payload = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode('utf-8')
    if sealed:
        expected_sha256 = historical_cold2_report_sha256(case.name, case.recording_marker)
        require(hashlib.sha256(payload).hexdigest() == expected_sha256,
                'Reconstructed cold2 report differs from its registered SHA-256')
    sys.stdout.flush()
    buf = sys.stdout.buffer
    view = memoryview(payload)
    offset = 0
    while offset < len(view):
        written = buf.write(view[offset:])
        if written is None or written <= 0:
            raise OSError('No progress writing report to stdout')
        offset += written
    buf.flush()
    return int(bool(report['blockers']))


if __name__ == '__main__':
    raise SystemExit(main())
