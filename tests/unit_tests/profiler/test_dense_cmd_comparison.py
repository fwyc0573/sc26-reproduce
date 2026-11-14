"""Verify complete strict CMD comparisons and simultaneous native timing/NVTX preparation."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tests/integration/megatron_fidelity'))
from compare_dense_native_cmd import compare, fake_control_samples


def controls(tmp_path):
    native_ranks = []
    fake_commands = []
    for rank in range(4):
        samples = []
        for ordinal in range(3):
            commands = []
            for name, count in [('forward_step', 4), ('backward_step', 4), ('optimizer_step', 1)]:
                for _ in range(count):
                    trace = f'rank:{rank}:{name}(duration=1.0,timestamp=10.0,batch_id=0,sub_operations=[])'
                    commands.append({'name': name, 'duration_ms': 1.0,
                                     'sub_operations': [], 'trace': trace})
            samples.append({'ordinal': ordinal, 'measured': ordinal >= 1,
                'forward_count': 4, 'backward_count': 4, 'finalization_count': 1,
                'optimizer_count': 1, 'wall_ms': 10.0,
                'optimizer': {'update_successful': True, 'grad_norm_finite': True},
                'commands': commands, 'trace_records': [row['trace'] for row in commands]})
        native_ranks.append({'rank': rank, 'samples': samples, 'cmd_timing_enabled': True, 'execution_completed': True})
        path = tmp_path / f'rank{rank}.json'
        path.write_text(json.dumps({'samples': samples}))
        fake_commands.append({'mode': 'on', 'repetition': 0, 'rank': rank,
            'returncode': 0, 'results': {'qualified_work': True},
            'command': ['python', 'capture.py', '--output', str(path)]})
    native = {'execution_completed': True, 'warmup_steps': 1, 'measured_steps': 2,
        'repetitions': 1, 'commands': [{'mode': 'on', 'repetition': 0, 'returncode': 0,
            'results': {'qualified_work': True, 'ranks': native_ranks}}]}
    fake = {'execution_completed': True, 'strict_work_qualified': True,
        'warmup_steps': 1, 'measured_steps': 2, 'repetitions': 1, 'commands': fake_commands}
    return native, fake


def test_strict_cmd_controls_preserve_complete_elapsed_comparison(tmp_path):
    native, fake = controls(tmp_path)
    normalized = fake_control_samples(fake, ('on',))
    assert normalized['qualified_fake_work'] is True
    assert 'qualified_fake_activity' not in normalized
    result = compare(native, normalized, 0.05, ('on',))
    assert result['native_measured_rank_steps'] == result['fake_matched_rank_steps'] == 8
    assert all(row['phases']['total']['relative_difference_percent'] == 0 for row in result['samples'])
    assert result['pure_compute_qualified'] is result['formal_acceptance_passed'] is False


@pytest.mark.parametrize('fault', ['rank_missing', 'duplicate', 'window_missing', 'ordinal', 'strict_work'])
def test_strict_cmd_controls_reject_incomplete_or_unqualified_work(tmp_path, fault):
    _, fake = controls(tmp_path)
    if fault == 'rank_missing':
        fake['commands'].pop()
    elif fault == 'duplicate':
        fake['commands'].append(deepcopy(fake['commands'][0]))
    elif fault == 'strict_work':
        fake['strict_work_qualified'] = False
    else:
        path = Path(fake['commands'][0]['command'][-1])
        capture = json.loads(path.read_text())
        if fault == 'window_missing':
            capture['samples'].pop()
        else:
            capture['samples'][2]['ordinal'] = 1
        path.write_text(json.dumps(capture))
    with pytest.raises(ValueError):
        fake_control_samples(fake, ('on',))


def test_cmd_comparison_requires_every_requested_mode(tmp_path):
    native, fake = controls(tmp_path)
    with pytest.raises(ValueError, match='coverage'):
        fake_control_samples(fake, ('on', 'on_nvtx'))
    normalized = fake_control_samples(fake, ('on',))
    with pytest.raises(ValueError, match='coverage'):
        compare(native, normalized, 0.05)


def test_native_cmd_and_nsight_command_keeps_same_timing_window(tmp_path):
    command = [sys.executable, str(ROOT / 'tests/integration/megatron_fidelity/run_old_dense_native_controls.py'),
        '--cloud-directory', '/mnt/codesign-exp/ycfeng/cmd_nvtx_command_test',
        '--local-report', str(tmp_path / 'report.json'), '--warmup-steps', '5',
        '--measured-steps', '10', '--repetitions', '3', '--modes', 'on_nvtx', '--dry-run']
    prepared = json.loads(subprocess.check_output(command, text=True))
    assert len(prepared['commands']) == 3
    for row in prepared['commands']:
        args = row['command']
        assert args[:2] == ['nsys', 'profile']
        assert args[args.index('--do-trace') + 1] == 'True'
        assert args[args.index('--trace-start') + 1] == '6'
        assert args[args.index('--train-iters') + 1] == '15'
        assert args[args.index('--trace-kernel-boundary-sync-mode') + 1] == 'none'
        assert '--trace-kernel-ground-truth-phase' in args


def test_strict_cmd_controls_skip_completed_nsight_export_entries(tmp_path):
    _, fake = controls(tmp_path)
    fake['commands'].append({'tag': 'rank0_on_nvtx_export', 'returncode': 0,
                             'command': ['nsys', 'export', '--type=sqlite']})
    normalized = fake_control_samples(fake, ('on',))
    assert len(normalized['runs']) == 4
