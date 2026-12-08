"""Produce and verify the Dense CPU readiness evidence without allocating a worker."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
HARNESS = Path('tests/integration/megatron_fidelity')
TARGET = Path('/data/ycfeng/tmp/megatron-target-685fb8b')
TARGET_COMMIT = '685fb8bd970185e9ac3283fe32a5d6667bf4b268'
PYTHON = '/data/ycfeng/envs/megatron-core020-cu130/bin/python'
# Sorted, newline-terminated node IDs from independent collection of the 13 files below.
NODE_INVENTORY = '88d665f1aeed14b9f4f70dfee2a2514ee577b8a17225157fa11c9fbcab570f0e'
# Relative paths observed in both fixed analytical runs and independently by simulator_source_hashes().
SIMULATION_SOURCES = 'e0ee2a50717665e9e080c073980c829da848b2fe2b0d76f3d2c634abc8472793'
TEST_FILES = (
    *(f'megatron-sim-engine/tests/unit/test_simu_engine_{name}.py' for name in
      ('batch_compute', 'pipeline_batch_compute', 'cc_semantics', 'ep_exp_semantics',
       'gradient_finalize_compute', 'tp_finalization_compute')),
    'tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py',
    *(f'tests/unit_tests/profiler/test_{name}.py' for name in
      ('core020_backward_provenance', 'cmd_trace_controls', 'cmd_kernel_ground_truth_nvtx',
       'native_compute_scopes', 'native_cmd_activity', 'native_event_activity')),
)
PROBE_SCRIPTS = {
    'capture': 'probe_target_capture', 'dense_replay': 'probe_target_dense_replay',
    'late_root': 'probe_target_loss_scale_provenance', 'pipeline2': 'probe_target_pipeline_schedule',
    'pipeline8': 'probe_target_pipeline_schedule', 'simulation2': 'simulate_trace_step',
    'simulation8': 'simulate_trace_step',
}
# The coordinator imports the registry and the parser itself, outside the observed child processes.
PARENT_FILES = (HARNESS / Path(__file__).name, HARNESS / 'target_timing_cases.py',
                Path('megatron-sim-engine/src/core/megatron_trace.py'))


def require(condition, message):
    if not condition:
        raise ValueError('Dense CPU readiness: ' + message)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def target_owner(case, native_submission):
    raw = Path(native_submission).read_bytes()
    owner = json.loads(raw)
    require(owner['case'] == case.name and owner['marker'] == case.native_marker and owner['freeze_released'] is True
            and owner['target_commit'] == TARGET_COMMIT and owner['target_source'] == str(TARGET), 'foreign native owner')
    require(type(owner['owner_exit_code']) is int and owner['owner_exit_code'] == 0
            and owner['terminal']['phase'] == 'Succeeded' and owner['source_hashes_unchanged'] is True,
            'native owner did not complete with unchanged sources')
    pins = {p: h for p, h in owner['source_sha256'].items() if Path(p).is_relative_to(TARGET)}
    require(all(str(path) in pins for path in TARGET.rglob('*.py')), 'native owner missing target Python source')
    require(str(TARGET / 'megatron/core/pipeline_parallel/schedules.py') in pins, 'native owner has no target schedule')
    return sha256(raw).hexdigest(), pins


def file_hash(path):
    require(path.resolve() == path and path.is_file(), f'missing or redirected source: {path}')
    return sha256(path.read_bytes()).hexdigest()


def project_path(relative):
    return ('..' not in relative.parts and relative.suffix == '.py' and not relative.is_absolute()
            and (len(relative.parts) == 1 or relative.parts[0] in ('megatron', 'tests', 'megatron-sim-engine')))


def observed_sources(ready, owner_pins):
    root = Path(ready['source_root'])
    require(root.is_absolute() and '..' not in root.parts and not TARGET.is_relative_to(root)
            and not root.is_relative_to(TARGET), 'invalid checkout coordinates')
    paths = {str(root / p) for p in PARENT_FILES} | owner_pins.keys()
    for entry in [ready['pytest'], *ready['probes'].values()]:
        paths.update(entry['source_reads'])
    relocated = {}
    for name in paths:
        path = Path(name)
        if path.is_relative_to(root) and project_path(path.relative_to(root)):
            relocated[name] = ROOT / path.relative_to(root)
        else:
            require(name in owner_pins, f'unowned execution source: {name}')
            relocated[name] = path
    return relocated


def check_nodes(suite):
    nodes = suite['collected']
    require(isinstance(nodes, list) and all(type(n) is str for n in nodes)
            and len(nodes) == len(set(nodes)) and set(n.split('::')[0] for n in nodes) == set(TEST_FILES)
            and sha256(('\n'.join(sorted(nodes)) + '\n').encode()).hexdigest() == NODE_INVENTORY,
            'wrong pytest node inventory')
    require(suite['deselected'] == [] and set(suite['results']) == set(nodes)
            and all(result == [['setup', 'passed'], ['call', 'passed'], ['teardown', 'passed']]
                    for result in suite['results'].values()), 'missing or nonpassing pytest phase')


def check_capture(report):
    modes = ('off', 'on', 'nvtx', 'on_nvtx')
    rows = report['cases']
    require(Counter((r['timing_mode'], r['record_overlap_events'], r['rank']) for r in rows)
            == Counter((mode, overlap, rank) for mode in modes for overlap in (False, True) for rank in (0, 2)),
            'capture mode/rank coverage')
    for row in rows:
        mode, stage = row['timing_mode'], row['rank'] // 2
        traced = mode in ('on', 'on_nvtx')
        require(row['stage'] == stage and (row['forward'], row['backward'], row['optimizer']) == (4, 4, 1)
                and row['native_p2p_calls'] == 6 and row['pipeline_records'] == (8 if traced else 0)
                and row['trace_operations'] == ((16 if stage == 0 else 20) if traced else 0)
                and type(row['nvtx_ranges']) is int and (row['nvtx_ranges'] > 0 if 'nvtx' in mode
                                                        else row['nvtx_ranges'] == 0), 'capture operations')


def check_replay(report):
    require(sorted(r['stage'] for r in report['cases']) == [0, 1], 'Dense replay stages')
    for r in report['cases']:
        require(r['initial_model_optimizer_scheduler_rng_exact'] is True and r['native_functions_restored'] is True
                and r['qualified_replay_steps'] == r['native_steps'] == r['timing_replay_steps'] == 2
                and r['receives_preserved'] == r['timing_replay_receives'] == 8
                and r['parallel_delegate_received_original_send'] is True, 'Dense replay semantics')


def check_late_root(report):
    rows = report['cases']
    require(Counter((r['mode'], r['deallocate']) for r in rows)
            == Counter((m, d) for m in ('off', 'nvtx') for d in (False, True)), 'late-root case coverage')
    for row in rows:
        nvtx = row['mode'] == 'nvtx'
        require(row['actual_input_gradients'] == [32., 48.] and row['pushes'] == row['pops']
                and (row['pushes'] > 0 if nvtx else row['pushes'] == 0), 'late-root gradient or ranges')
        nodes = row['observations']
        require(len(nodes) == 4 and nodes[0]['node'] == 'MulBackward0'
                and all(bool(n['labels']) == nvtx for n in nodes), 'late-root autograd provenance')


def geometry(stages):
    return (4, 4) if stages == 2 else (8, 8)


def check_pipeline(report, pp):
    world, micro = geometry(pp)
    require(report['topology'] == {'world': world, 'pipeline_stages': pp, 'microbatches': micro}
            and [r['rank'] for r in report['cases']] == list(range(world)), 'pipeline topology or rank coverage')
    for row in report['cases']:
        stage = row['rank'] // (world // pp)
        # The source-bound native probe checks the precise operation order and schedule states.
        operations = Counter({op: micro for op in ('recv_forward', 'send_backward') if stage > 0})
        if stage < pp - 1:
            operations.update({'send_forward': micro, 'recv_backward': micro})
        require(row['stage'] == stage and row['forward'] == row['backward'] == micro and row['optimizer'] == 1
                and row['native_transport_calls'] > 0 and row['trace_records'] > row['pipeline_records']
                and row['pipeline_records'] == len(row['pipeline_states']) == sum(operations.values())
                and Counter(row['pipeline_names']) == operations, 'pipeline rank work or transport coverage')


def check_simulation(report, pp, directory):
    world, micro = geometry(pp)
    require(report['topology'] == dict(world_size=world, local_size=world, pp_size=pp, tp_size=1,
                                       exp_size=1, cp_size=1, dp_size=world // pp)
            and report['microbatches'] == micro and report['case'] == 'dense' and report['backend'] == 'analytical'
            and report['no_pending_work'] is True and report['overlap_mode'] == 'off'
            and report['completed_ranks'] == list(range(world)) and [r['rank'] for r in report['ranks']] == list(range(world))
            and report['trace_directory'] == str(directory / f'pipeline{pp}')
            and report['schedule_directory'] == str(directory / f'schedule{pp}'), 'simulator topology, inputs or completion')
    for row in report['ranks']:
        counts = dict(optimizer_step=3, get_batch=micro, forward_step=micro, backward_step=micro)
        if row['rank'] // (world // pp) == pp - 1:
            counts['loss_func'] = micro
        require(row['counts'] == counts == Counter(op['name'] for op in row['compute'])
                and row['finish_ms'] > row['start_ms'] and bool(row['communication']), 'simulator rank work')
    require(report['distributed_step_ms'] == max(r['finish_ms'] for r in report['ranks']), 'simulator step completion')


def arguments(name, root, directory):
    if name == 'pytest':
        return ['pytest', '-q', '-c', '/dev/null', '--rootdir', str(root), '--noconftest', '--import-mode=prepend',
                '-p', 'no:cacheprovider', '--basetemp', str(directory / 'pytest-temp'), *TEST_FILES]
    script = str(root / HARNESS / (PROBE_SCRIPTS[name] + '.py'))
    if name.startswith('simulation'):
        pp = int(name[-1])
        world, micro = geometry(pp)
        return [script, '--case', 'dense', '--trace-directory', str(directory / f'pipeline{pp}'),
                '--schedule-directory', str(directory / f'schedule{pp}'), '--report', str(directory / (name + '.json')),
                '--world-size', str(world), '--local-size', str(world), '--pp-size', str(pp), '--tp-size', '1',
                '--exp-size', '1', '--microbatches', str(micro)]
    command = [script, '--target-source', str(TARGET)]
    if name.startswith('pipeline'):
        return command + ['--output-directory', str(directory / name), '--pipeline-stages', name[-1]]
    command += ['--output', str(directory / (name + '.json'))]
    return command + ['--case', 'dense', '--directory', str(directory / 'dense_fixture')] if name == 'dense_replay' else command


def required_reads(name, root):
    # Project sources read by the fixed probes and tests, including their AST-only inputs.
    harness = root / HARNESS
    profiler = root / 'megatron/profiler'
    if name == 'pytest':
        paths = {root / p for p in (*TEST_FILES, 'tests/__init__.py', 'tests/unit_tests/__init__.py',
                 'tests/performance/analyze_nsys_cmd_kernel_breakdown.py',
                 'megatron-sim-engine/tools/data_prep/common/megatron_trace_utils.py',
                 'megatron/core/pipeline_parallel/schedules.py', 'megatron/training/training.py',
                 'pretrain_llama.py', 'megatron/core/optimizer/optimizer.py')}
        paths.update(profiler / f for f in ('cmd.py', 'utils.py', 'core020_capture.py'))
        paths.update(harness / f for f in ('analyze_nsys_launches.py', 'analyze_old_dense_controls.py',
                     'analyze_old_dense_native_controls.py', 'build_active_compute_trace.py',
                     'compare_native_cmd_activity.py', 'compare_native_event_activity.py', 'run_old_dense_native_controls.py'))
    else:
        paths = {harness / (PROBE_SCRIPTS[name] + '.py')}
        if name.startswith('simulation'):
            paths.add(root / 'megatron-sim-engine/src/core/simu_engine.py')
        else:
            paths.add(TARGET / 'megatron/core/pipeline_parallel/schedules.py')
            if name == 'dense_replay':
                paths.update(harness / f for f in ('audit_old_dense_work.py', 'compare_dense_work_audits.py',
                             'dense_reduction_replay.py', 'target_dense_replay.py', 'target_reduction_capture.py',
                             'target_timing_cases.py', 'target_work_audit.py', 'tensor_difference.py'))
            else:
                paths.update(profiler / f for f in ('cmd.py', 'core020_capture.py', 'cp_primitives.py'))
                if name.startswith('pipeline'):
                    paths.add(harness / 'probe_target_capture.py')
    return {str(p) for p in paths}


def embedded_sources(name, root):
    if name == 'late_root':
        return {str(root / HARNESS / 'probe_target_loss_scale_provenance.py'),
                str(TARGET / 'megatron/core/pipeline_parallel/schedules.py'),
                *(str(root / 'megatron/profiler' / f) for f in ('cmd.py', 'core020_capture.py'))}
    if name == 'dense_replay':
        return {str(root / HARNESS / f) for f in ('probe_target_dense_replay.py', 'target_dense_replay.py')}
    return set()


def case_identity(case):
    require(case.name == 'dense' and case.family == 'dense' and case.configuration is None
            and not case.overlap_grad_reduce and (case.world, case.tp, case.pp, case.ep, case.microbatches) == (4, 1, 2, 1, 4),
            'expected the registered non-overlap Dense case')
    return dict(case=case.name, native_marker=case.native_marker, operand_marker=case.operand_marker,
                target_source=str(TARGET), target_commit=TARGET_COMMIT)


def validate(case, ready, current, owner):
    require(all(ready[k] == v for k, v in case_identity(case).items()) and ready['passed'] is True
            and ready['execution_completed'] is True and ready['python'] == PYTHON, 'foreign case, target or execution')
    root, directory = Path(ready['source_root']), Path(ready['output_directory'])
    require(all(p.is_absolute() and '..' not in p.parts for p in (root, directory)) and root != TARGET,
            'invalid source or output coordinates')
    pins = ready['source_sha256']
    owner_sha, target = owner
    require(ready['native_submission_sha256'] == owner_sha and target.items() <= pins.items(), 'native owner or target pins')
    require(pins == current, 'source inventory or digest differs from current checkout or target')
    require(ready['source_before_sha256'] == ready['source_after_sha256'] == digest(pins), 'source changed during run')
    require(set(ready['probes']) == set(PROBE_SCRIPTS), 'wrong probe inventory')
    for name, entry in [('pytest', ready['pytest']), *ready['probes'].items()]:
        require(entry['argv'] == arguments(name, root, directory) and type(entry['returncode']) is int
                and entry['returncode'] == 0, f'{name} invocation or exit status')
        reads = entry['source_reads']
        require(isinstance(reads, list) and len(set(reads)) == len(reads)
                and required_reads(name, root) <= set(reads) <= pins.keys(), f'{name} execution source binding')
        if name.startswith('simulation'):
            project_reads = sorted(str(Path(p).relative_to(root)) for p in reads if Path(p).is_relative_to(root))
            require(digest(project_reads) == SIMULATION_SOURCES, f'{name} simulator source inventory')
        report = entry['report']
        require(digest(report) == entry['report_sha256'], f'{name} report digest')
        if name == 'pytest':
            check_nodes(report)
            continue
        require(report['execution_completed'] is True, f'{name} incomplete')
        if name not in ('late_root', 'simulation2', 'simulation8'):
            require(report['passed'] is True, f'{name} failed')
        sources = embedded_sources(name, root)
        if sources:
            require(report['source_sha256'] == {p: pins[p] for p in sources} and sources <= set(reads),
                    f'{name} embedded source hashes')
        if name == 'capture':
            check_capture(report)
        elif name == 'dense_replay':
            check_replay(report)
        elif name == 'late_root':
            check_late_root(report)
        elif name.startswith('pipeline'):
            check_pipeline(report, int(name[-1]))
        else:
            check_simulation(report, int(name[-1]), directory)
    return dict(source_count=len(pins), pytest_node_count=len(ready['pytest']['report']['collected']),
                probe_count=len(ready['probes']), refrozen=[], unobserved=[])


def require_dense_readiness(case, ready, native_submission):
    """Validate a decoded receipt against this checkout; return small evidence for both consumers."""
    try:
        owner = target_owner(case, native_submission)
        current = {name: file_hash(path) for name, path in observed_sources(ready, owner[1]).items()}
        return validate(case, ready, current, owner)
    except (KeyError, TypeError, IndexError, AttributeError, OSError, OverflowError) as error:
        raise ValueError(f'Dense CPU readiness: malformed or unavailable evidence: {error}') from error


def write_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


class NodeResults:
    def __init__(self):
        self.report = dict(collected=[], deselected=[], results={})

    def pytest_collection_finish(self, session):
        self.report['collected'] = [item.nodeid for item in session.items]

    def pytest_deselected(self, items):
        self.report['deselected'].extend(item.nodeid for item in items)

    def pytest_runtest_logreport(self, report):
        outcome = 'xfail' if hasattr(report, 'wasxfail') else report.outcome
        self.report['results'].setdefault(report.nodeid, []).append([report.when, outcome])


def run_component(name, directory, argv):
    """Run in a fresh CPU interpreter. Include AST source reads as well as executed modules."""
    seen = set()
    roots = (str(ROOT) + '/', str(TARGET) + '/')

    def observe(event, args):
        if event == 'exec':
            path = args[0].co_filename
        elif event == 'open':
            path = args[0]
        else:
            return
        if isinstance(path, str) and path.endswith(('.py', '.so')):
            if not path.startswith('/'):
                path = os.path.abspath(path)
            if path.startswith(roots) and os.path.isfile(path):
                seen.add(os.path.realpath(path))
            elif any(part in path for part in ('/megatron-sim-engine/', '/tests/integration/megatron_fidelity/',
                                               '/megatron/core/', '/megatron/training/', '/megatron/profiler/')):
                if os.path.isfile(path):
                    seen.add(path)  # The parent rejects project modules outside the frozen roots.

    sys.addaudithook(observe)
    try:
        if name == 'pytest':
            import pytest
            plugin = NodeResults()
            code = pytest.main(argv[1:], plugins=[plugin])
            write_json(directory / 'pytest.json', plugin.report)
            return code
        sys.argv = argv
        runpy.run_path(argv[0], run_name='__main__')
    finally:
        write_json(directory / (name + '-sources.json'), sorted(seen))


def make_schedule(pp, directory):
    path = ROOT / 'megatron-sim-engine/src/core/megatron_trace.py'
    spec = importlib.util.spec_from_file_location('dense_readiness_trace', path)
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    schedule = directory / f'schedule{pp}'
    schedule.mkdir()
    world, _ = geometry(pp)
    keys = ('batch_id', 'mg_state', 'description', 'group_kind', 'input__shape', 'input__dtype')
    for stage in range(pp):
        rank = stage * (world // pp)
        trace = directory / f'pipeline{pp}' / f'rank{rank}.txt'
        with (schedule / f'stage{stage}_scheduling_plan.txt').open('x') as output:
            for line in trace.read_text().splitlines():
                prefix, source_rank, command = line.split(':', 2)
                require((prefix, source_rank) == ('rank', str(rank)), f'pipeline trace rank: {trace}')
                name, fields = parser.parse_megatron_cmd(command, rank)
                values = ','.join(f'{key}={fields.get(key)}' for key in keys)
                output.write(f'stage:{stage}:{name}({values},duration=None)\n')


def produce(case, directory, native_submission):
    require(not directory.exists(), f'output directory already exists: {directory}')
    require(sys.executable == PYTHON and not sys.flags.optimize, f'use {PYTHON} with assertions enabled')
    owner = target_owner(case, native_submission)
    # Snapshot possible project inputs once before starting. Keep only actual project reads in the receipt.
    candidates = [*ROOT.glob('*.py'), *(p for sub in ('megatron', 'megatron-sim-engine', 'tests')
                                       for p in (ROOT / sub).rglob('*.py')), *map(Path, owner[1])]
    before = {str(p): file_hash(p) for p in candidates}
    require(owner[1].items() <= before.items(), 'fixed target differs from original native owner')
    directory.mkdir(exist_ok=False)
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(map(str, (ROOT / HARNESS, TARGET))), 'PYTHONSAFEPATH': '1',
           'PYTHONOPTIMIZE': '0', 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTEST_ADDOPTS': '',
           'PYTEST_PLUGINS': '', 'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1', 'CUDA_VISIBLE_DEVICES': '',
           'SIMULATOR_HARDWARE_TYPE': 'H800_SXM', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'TMPDIR': str(directory),
           'PYTHONPYCACHEPREFIX': str(directory / 'empty-pycache')}
    bootstrap = ('import sys; from pathlib import Path; from dense_cpu_readiness import run_component; '
                 'sys.exit(run_component(sys.argv[1], Path(sys.argv[2]), sys.argv[3:]))')

    def execute(name):
        argv = arguments(name, ROOT, directory)
        log = directory / (name + '.log')
        with log.open('x') as stream:
            result = subprocess.run([PYTHON, '-B', '-c', bootstrap, name, str(directory), *argv], cwd=ROOT, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
        require(result.returncode == 0, f'{name} exited {result.returncode}; see {log}')
        path = directory / name / 'business.json' if name.startswith('pipeline') else directory / (name + '.json')
        report = json.loads(path.read_bytes())
        reads = json.loads((directory / (name + '-sources.json')).read_bytes())
        require(set(reads) <= before.keys(), f'{name} read unpinned sources: {sorted(set(reads) - before.keys())}')
        return dict(argv=argv, returncode=result.returncode, source_reads=reads, report=report, report_sha256=digest(report))

    def run_group(name):
        rows = {name: execute(name)}
        if name.startswith('pipeline'):
            check_pipeline(rows[name]['report'], int(name[-1]))
            make_schedule(int(name[-1]), directory)
            simulator = 'simulation' + name[-1]
            rows[simulator] = execute(simulator)
        return rows

    names = ['pytest', 'capture', 'dense_replay', 'late_root', 'pipeline2', 'pipeline8']
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = {k: v for group in pool.map(run_group, names) for k, v in group.items()}
    ready = dict(**case_identity(case), python=sys.executable, source_root=str(ROOT), output_directory=str(directory),
                 native_submission_sha256=owner[0],
                 pytest=results.pop('pytest'), probes=results, passed=True, execution_completed=True)
    paths = observed_sources(ready, owner[1])
    pins = {p: before[p] for p in paths}
    after = {name: file_hash(path) for name, path in paths.items()}
    ready.update(source_sha256=pins, source_before_sha256=digest(pins), source_after_sha256=digest(after))
    evidence = validate(case, ready, after, target_owner(case, native_submission))
    write_json(directory / 'readiness.json', ready)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=['dense'], required=True)
    parser.add_argument('--output-directory', type=Path, required=True, help='New directory for logs, traces and candidate receipt')
    options = parser.parse_args()
    directory = options.output_directory.resolve()
    sys.pycache_prefix, sys.dont_write_bytecode = str(directory / 'empty-pycache'), True
    from target_timing_cases import get_case
    case = get_case(options.case)
    print(json.dumps(produce(case, directory, case.evidence()['native_submission']), sort_keys=True))


if __name__ == '__main__':
    main()
