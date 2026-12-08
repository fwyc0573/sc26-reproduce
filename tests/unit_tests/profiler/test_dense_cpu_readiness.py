"""Dense CPU admission contract and test-only receipts for both consuming entry points."""

from collections import Counter
from functools import lru_cache
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tests/integration/megatron_fidelity'))
import dense_cpu_readiness as readiness
from target_timing_cases import get_case


@lru_cache(maxsize=1)
def collected_nodes():
    # Collect once per test interpreter. No test or probe is executed by this fixture.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTEST_ADDOPTS='',
               PYTEST_PLUGINS='', PYTHONSAFEPATH='1', SIMULATOR_HARDWARE_TYPE='H800_SXM',
               PYTHONPATH=str(ROOT / readiness.HARNESS))
    result = subprocess.run([readiness.PYTHON, '-B', '-m', 'pytest', '-q', '--collect-only', '-c', '/dev/null',
                             '--rootdir', str(ROOT), '--noconftest', '--import-mode=prepend', '-p', 'no:cacheprovider',
                             *readiness.TEST_FILES], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    assert result.returncode == 0, result.stdout
    return tuple(n for n in result.stdout.splitlines() if n.split('::')[0] in readiness.TEST_FILES)


@lru_cache(maxsize=1)
def simulator_reads():
    # Discover the analytical backend's registered modules once, without executing a simulation.
    env = dict(os.environ, PYTHONPATH=str(ROOT / readiness.HARNESS), PYTHONSAFEPATH='1',
               SIMULATOR_HARDWARE_TYPE='H800_SXM', CUDA_VISIBLE_DEVICES='')
    script = ('from simulate_trace_step import simulator_source_hashes; '
              'import json; print(json.dumps(sorted(simulator_source_hashes())))')
    return frozenset(json.loads(subprocess.check_output([readiness.PYTHON, '-B', '-c', script], cwd=ROOT, env=env)))


def synthetic_reports(directory):
    nodes = collected_nodes()
    reports = {'pytest': dict(collected=list(nodes), deselected=[], results={n: [[phase, 'passed'] for phase in
               ('setup', 'call', 'teardown')] for n in nodes})}
    capture = []
    for mode, overlap, stage in product(('off', 'on', 'nvtx', 'on_nvtx'), (False, True), (0, 1)):
        timed = mode in ('on', 'on_nvtx')
        capture.append(dict(timing_mode=mode, record_overlap_events=overlap, rank=stage*2, stage=stage,
                            forward=4, backward=4, optimizer=1, native_p2p_calls=6, nvtx_ranges=int('nvtx' in mode),
                            pipeline_records=8 if timed else 0, trace_operations=(16 + 4*stage) if timed else 0))
    reports['capture'] = dict(passed=True, execution_completed=True, cases=capture)
    reports['dense_replay'] = dict(passed=True, execution_completed=True, cases=[dict(stage=s,
        initial_model_optimizer_scheduler_rng_exact=True, native_functions_restored=True,
        parallel_delegate_received_original_send=True, native_steps=2, timing_replay_steps=2, qualified_replay_steps=2,
        receives_preserved=8, timing_replay_receives=8) for s in range(2)])
    roots = []
    for mode, deallocate in product(('off', 'nvtx'), (False, True)):
        obs = [dict(node=n, labels=[f'fixture|op=backward_step|{phase}autograd_node={n}' for phase in ('', 'phase=compute|')]
                    if mode == 'nvtx' else []) for n in ('MulBackward0', 'SumBackward0', 'PowBackward0', 'torch::autograd::AccumulateGrad')]
        roots.append(dict(mode=mode, deallocate=deallocate, actual_input_gradients=[32., 48.], observations=obs,
                          pushes=int(mode == 'nvtx'), pops=int(mode == 'nvtx')))
    reports['late_root'] = dict(execution_completed=True, cases=roots)
    for world, pp, micro in ((4, 2, 4), (8, 8, 8)):
        cases, ranks = [], []
        for rank in range(world):
            stage = rank // (world // pp)
            names = ((['recv_forward', 'send_backward'] if stage else []) +
                     (['send_forward', 'recv_backward'] if stage < pp - 1 else [])) * micro
            cases.append(dict(rank=rank, stage=stage, forward=micro, backward=micro, optimizer=1,
                              native_transport_calls=micro, pipeline_records=len(names), pipeline_names=names,
                              pipeline_states=['steady'] * len(names), trace_records=3*micro + len(names)))
            counts = dict(optimizer_step=3, get_batch=micro, forward_step=micro, backward_step=micro)
            if stage == pp - 1:
                counts['loss_func'] = micro
            ranks.append(dict(rank=rank, counts=counts, compute=[{'name': n} for n in Counter(counts).elements()],
                              start_ms=0, finish_ms=1, communication=[{'duration': 1}]))
        reports[f'pipeline{pp}'] = dict(passed=True, execution_completed=True, cases=cases,
                                        topology=dict(world=world, pipeline_stages=pp, microbatches=micro))
        reports[f'simulation{pp}'] = dict(case='dense', backend='analytical', overlap_mode='off', execution_completed=True,
            no_pending_work=True, microbatches=micro, ranks=ranks, completed_ranks=list(range(world)), distributed_step_ms=1,
            trace_directory=str(directory / f'pipeline{pp}'), schedule_directory=str(directory / f'schedule{pp}'),
            topology=dict(world_size=world, local_size=world, pp_size=pp, tp_size=1, exp_size=1, cp_size=1, dp_size=world//pp))
    return reports


def synthetic_readiness(case, *, target, monkeypatch, native_submission):
    """Read the selected test owner and build evidence accepted by the production verifier."""
    target = Path(target).resolve()
    native_submission = Path(native_submission).resolve(strict=True)
    scratch_parent = native_submission.parent
    temp_roots = (Path('/data/ycfeng/tmp'), Path(tempfile.gettempdir()).resolve())
    if not any(root in scratch_parent.parents for root in temp_roots) or any(
            scratch_parent.is_relative_to(root) for root in (ROOT, readiness.TARGET, target)):
        raise ValueError('Synthetic readiness requires a temporary owner directory outside the checkout and target')
    monkeypatch.setattr(readiness, 'TARGET', target)
    owner_sha, pins = readiness.target_owner(case, native_submission)
    if json.loads(native_submission.read_bytes()).get('synthetic_test_fixture') is not True:
        raise ValueError('Synthetic readiness requires an explicitly marked test owner')
    directory = Path(tempfile.mkdtemp(prefix='dense-readiness-', dir=scratch_parent))
    reports = synthetic_reports(directory)
    entries = {}
    for name, report in reports.items():
        sources = readiness.embedded_sources(name, ROOT)
        if sources:
            report['source_sha256'] = {p: readiness.file_hash(Path(p)) for p in sources}
        reads = sources | readiness.required_reads(name, ROOT)
        if name.startswith('simulation'):
            reads.update(simulator_reads())
        reads = sorted(reads)
        entries[name] = dict(argv=readiness.arguments(name, ROOT, directory), returncode=0, source_reads=reads,
                             report=report, report_sha256=readiness.digest(report))
    ready = dict(**readiness.case_identity(case), passed=True, execution_completed=True, python=readiness.PYTHON,
                 source_root=str(ROOT), output_directory=str(directory), native_submission_sha256=owner_sha,
                 pytest=entries.pop('pytest'), probes=entries)
    current = {p: readiness.file_hash(local) for p, local in readiness.observed_sources(ready, pins).items()}
    ready.update(source_sha256=current, source_before_sha256=readiness.digest(current), source_after_sha256=readiness.digest(current))
    readiness.require_dense_readiness(case, ready, native_submission)
    return ready


@pytest.fixture
def dense(tmp_path, monkeypatch):
    target = tmp_path / 'target'
    schedule = target / 'megatron/core/pipeline_parallel/schedules.py'
    schedule.parent.mkdir(parents=True)
    schedule.write_text('# Synthetic native schedule.\n')
    case = get_case('dense')
    owner = tmp_path / 'native.json'
    readiness.write_json(owner, dict(synthetic_test_fixture=True, case=case.name, marker=case.native_marker, freeze_released=True,
        owner_exit_code=0, terminal={'phase': 'Succeeded'}, source_hashes_unchanged=True,
        target_commit=readiness.TARGET_COMMIT, target_source=str(target), source_sha256={str(schedule): readiness.file_hash(schedule)}))
    return synthetic_readiness(case, target=target, monkeypatch=monkeypatch, native_submission=owner)


@pytest.mark.parametrize('fault', ['missing_node', 'wrong_node', 'failed_teardown', 'deselected'])
def test_pytest_inventory_and_results(dense, fault):
    row = dense['pytest']; suite = row['report']; node = suite['collected'][0]
    if fault in ('missing_node', 'wrong_node'):
        phases = suite['results'].pop(node)
        suite['collected'].remove(node)
        if fault == 'wrong_node':
            wrong = node + '[uncollected]'
            suite['collected'].append(wrong)
            suite['results'][wrong] = phases
    elif fault == 'failed_teardown':
        suite['results'][node][-1][1] = 'failed'
    else:
        suite['deselected'].append(node)
    row['report_sha256'] = readiness.digest(suite)
    with pytest.raises(ValueError, match='pytest'):
        readiness.require_dense_readiness(get_case('dense'), dense, readiness.TARGET.parent / 'native.json')


@pytest.mark.parametrize('name', readiness.PROBE_SCRIPTS)
def test_wrong_probe_business_with_passing_exit(dense, name):
    entry = dense['probes'][name]; report = entry['report']
    if name == 'capture':
        report['cases'][0]['native_p2p_calls'] = 0
    elif name == 'dense_replay':
        report['cases'][1]['parallel_delegate_received_original_send'] = False
    elif name == 'late_root':
        report['cases'][0]['actual_input_gradients'] = [48., 32.]
    elif name.startswith('pipeline'):
        report['cases'][-1]['stage'] = 0
    else:
        report['ranks'][-1]['counts']['get_batch'] -= 1
    entry['report_sha256'] = readiness.digest(report)
    with pytest.raises(ValueError):
        readiness.require_dense_readiness(get_case('dense'), dense, readiness.TARGET.parent / 'native.json')


@pytest.mark.parametrize('fault', ['case', 'target_commit', 'target_source', 'owner', 'target_bytes', 'source', 'missing_pin',
                                   'before_after', 'foreign_source', 'wrong_argv', 'probe_report_pin', 'missing_probe'])
def test_case_target_and_source_binding(dense, fault):
    if fault in ('case', 'target_commit', 'target_source'):
        dense[fault] = 'foreign'
    elif fault == 'owner':
        dense['native_submission_sha256'] = '0' * 64
    elif fault == 'target_bytes':
        (readiness.TARGET / 'megatron/core/pipeline_parallel/schedules.py').write_text('# changed fixture\n')
    elif fault in ('source', 'missing_pin'):
        path = str(ROOT / 'megatron-sim-engine/src/core/simu_engine.py')
        if fault == 'source':
            dense['source_sha256'][path] = '0' * 64
        else:
            del dense['source_sha256'][path]
        dense['source_before_sha256'] = dense['source_after_sha256'] = readiness.digest(dense['source_sha256'])
    elif fault == 'before_after':
        dense['source_after_sha256'] = '0' * 64
    elif fault == 'foreign_source':
        dense['pytest']['source_reads'].append('/some/other/checkout/foreign.py')
    elif fault == 'wrong_argv':
        dense['probes']['capture']['argv'][2] = '/different/target'
    elif fault == 'probe_report_pin':
        row = dense['probes']['late_root']
        row['report']['source_sha256'].clear()
        row['report_sha256'] = readiness.digest(row['report'])
    else:
        dense['probes'].pop('pipeline8')
    with pytest.raises(ValueError):
        readiness.require_dense_readiness(get_case('dense'), dense, readiness.TARGET.parent / 'native.json')


def test_consumed_native_owner_can_relocate_but_cannot_change(dense, tmp_path):
    owner = tmp_path / 'relocated-owner.json'
    owner.write_bytes((tmp_path / 'native.json').read_bytes())
    result = readiness.require_dense_readiness(get_case('dense'), dense, owner)
    assert result['probe_count'] == 7 and result['pytest_node_count'] == 110
    owner.write_bytes(owner.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='native owner'):
        readiness.require_dense_readiness(get_case('dense'), dense, owner)


def test_delivery_checkout_requires_identical_observed_sources(dense, tmp_path, monkeypatch):
    checkout = tmp_path / 'delivery'
    for name in dense['source_sha256']:
        path = Path(name)
        if path.is_relative_to(ROOT):
            copy = checkout / path.relative_to(ROOT)
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(path.read_bytes())
    monkeypatch.setattr(readiness, 'ROOT', checkout)
    owner = tmp_path / 'native.json'
    readiness.require_dense_readiness(get_case('dense'), dense, owner)
    (checkout / 'megatron/profiler/utils.py').write_text('# Changed delivery source.\n')
    with pytest.raises(ValueError, match='source inventory or digest'):
        readiness.require_dense_readiness(get_case('dense'), dense, owner)


@pytest.mark.parametrize(('component', 'relative'), [
    ('simulation2', 'megatron-sim-engine/src/core/comm_sim/nccl_comm.py'),
    ('simulation8', 'megatron-sim-engine/src/core/cc_backend/analytical_backend.py'),
    ('pytest', 'tests/integration/megatron_fidelity/compare_native_cmd_activity.py'),
    ('dense_replay', 'tests/integration/megatron_fidelity/dense_reduction_replay.py'),
])
def test_truncated_execution_reads_and_consistent_hashes(dense, component, relative):
    source = str(ROOT / relative)
    entry = dense['pytest'] if component == 'pytest' else dense['probes'][component]
    assert source in entry['source_reads']
    for row in [dense['pytest'], *dense['probes'].values()]:
        if source in row['source_reads']:
            row['source_reads'].remove(source)
    del dense['source_sha256'][source]
    dense['source_before_sha256'] = dense['source_after_sha256'] = readiness.digest(dense['source_sha256'])
    with pytest.raises(ValueError, match='source'):
        readiness.require_dense_readiness(get_case('dense'), dense, readiness.TARGET.parent / 'native.json')


@pytest.mark.parametrize(('field', 'invalid'), [('owner_exit_code', 1), ('terminal', {'phase': 'Failed'}),
                                                ('source_hashes_unchanged', False), ('target_python', None)])
def test_owner_must_complete_and_cover_target(dense, field, invalid):
    owner = readiness.TARGET.parent / 'native.json'
    doc = json.loads(owner.read_bytes())
    if field == 'target_python':
        (readiness.TARGET / 'unlisted.py').write_text('# Missing from the original owner.\n')
    else:
        doc[field] = invalid
    owner.write_text(json.dumps(doc))
    dense['native_submission_sha256'] = readiness.file_hash(owner)
    with pytest.raises(ValueError, match='native owner'):
        readiness.require_dense_readiness(get_case('dense'), dense, owner)
