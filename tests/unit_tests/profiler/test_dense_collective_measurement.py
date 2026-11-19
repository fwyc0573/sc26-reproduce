import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / 'task_memory/task_2026-11-12_megatron_trace_fidelity_migration'
SCRIPT = ROOT / 'tests/integration/megatron_fidelity/measure_dense_allreduce.py'
spec = importlib.util.spec_from_file_location('dense_collective_measurement', SCRIPT)
measurement = importlib.util.module_from_spec(spec)
spec.loader.exec_module(measurement)


def broadcast_cases():
    source = json.loads((TASK / 'target_qwen_batch_broadcast_cases_20261119zzcw.json').read_text())
    return {'group_size': source['group_size'],
            'cases': [dict(case, source_rank=0) for case in source['cases']]}


def write_cases(tmp_path, cases):
    document = tmp_path / 'cases.json'
    document.write_text(json.dumps(cases))
    return document


def test_actual_broadcast_payloads_and_legacy_allreduce_parse(tmp_path):
    cases = broadcast_cases()
    assert measurement.read_cases(write_cases(tmp_path, cases)) == cases
    assert [case['data_size_bytes'] for case in cases['cases']] == [2048, 65536, 1024]
    for case in cases['cases']:
        assert measurement.case_comm_func(case) == 'broadcast'
    retained = measurement.read_cases(TASK / 'target_dense_allreduce_cases_1115jf.json')
    assert len(retained['cases']) == 3
    assert all(measurement.case_comm_func(case) == 'all_reduce' for case in retained['cases'])
    assert any(case['source_rank'] >= retained['group_size'] for case in retained['cases'])


@pytest.mark.parametrize('source_rank', [-1, 2, 1.0, True, None, '0'])
def test_invalid_broadcast_source_rank(tmp_path, source_rank):
    cases = broadcast_cases()
    cases['cases'][0]['source_rank'] = source_rank
    with pytest.raises(ValueError, match='source rank'):
        measurement.read_cases(write_cases(tmp_path, cases))


@pytest.mark.parametrize('group_size', [1, 3, 2.0, True])
def test_invalid_group_size(tmp_path, group_size):
    cases = broadcast_cases()
    cases['group_size'] = group_size
    with pytest.raises(ValueError, match='two-rank'):
        measurement.read_cases(write_cases(tmp_path, cases))


def test_missing_broadcast_source_rank(tmp_path):
    cases = broadcast_cases()
    del cases['cases'][0]['source_rank']
    with pytest.raises(ValueError, match='source rank'):
        measurement.read_cases(write_cases(tmp_path, cases))


@pytest.mark.parametrize('shape', [[], [0], [-1, -1], [True, 256], [1.0, 256], '1,256'])
def test_invalid_shapes(tmp_path, shape):
    cases = broadcast_cases()
    cases['cases'][0]['tensor_shape'] = shape
    with pytest.raises(ValueError, match='dtype and shape'):
        measurement.read_cases(write_cases(tmp_path, cases))


@pytest.mark.parametrize('case_index', [0, 1, 2])
def test_inconsistent_broadcast_payload_bytes(tmp_path, case_index):
    cases = broadcast_cases()
    cases['cases'][case_index]['data_size_bytes'] += 1
    with pytest.raises(ValueError, match='payload bytes'):
        measurement.read_cases(write_cases(tmp_path, cases))


@pytest.mark.parametrize('comm_func', ['all_reduce', 'allreduce'])
def test_explicit_allreduce_names(tmp_path, comm_func):
    cases = broadcast_cases()
    cases['cases'] = [dict(cases['cases'][0], comm_func=comm_func, source_rank=7)]
    assert measurement.read_cases(write_cases(tmp_path, cases)) == cases


def test_unsupported_collective_and_unknown_dtype(tmp_path):
    cases = broadcast_cases()
    cases['cases'][0]['comm_func'] = 'all_gather'
    with pytest.raises(ValueError, match='Only all-reduce and broadcast'):
        measurement.read_cases(write_cases(tmp_path, cases))
    cases = broadcast_cases()
    cases['cases'][0]['tensor_dtype'] = 'torch.not_a_dtype'
    with pytest.raises(ValueError, match='dtype and shape'):
        measurement.read_cases(write_cases(tmp_path, cases))
    cases['cases'][0]['tensor_dtype'] = None
    with pytest.raises(ValueError, match='dtype and shape'):
        measurement.read_cases(write_cases(tmp_path, cases))


def mock_runtime(monkeypatch, event_ms=0.125, corrupt=False):
    observed = {'broadcast': [], 'all_reduce': [], 'barrier': [], 'synchronize': []}
    original_empty = torch.empty

    def empty(*args, **kwargs):
        kwargs['device'] = 'cpu'
        return original_empty(*args, **kwargs)

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, stop):
            return event_ms

    def broadcast(tensor, src):
        observed['broadcast'].append((src, list(tensor.shape), tensor.reshape(-1)[0].item()))
        tensor.fill_(True if tensor.dtype == torch.bool else src + 1)
        if corrupt:
            tensor.reshape(-1)[1] = False if tensor.dtype == torch.bool else -1

    def all_reduce(tensor):
        observed['all_reduce'].append(tensor.reshape(-1)[0].item())
        tensor.fill_(3)

    monkeypatch.setattr(measurement.torch, 'empty', empty)
    monkeypatch.setattr(measurement.torch.cuda, 'Event', Event)
    monkeypatch.setattr(measurement.torch.cuda, 'synchronize',
                        lambda: observed['synchronize'].append(True))
    monkeypatch.setattr(measurement.distributed, 'barrier',
                        lambda device_ids: observed['barrier'].append(device_ids))
    monkeypatch.setattr(measurement.distributed, 'broadcast', broadcast)
    monkeypatch.setattr(measurement.distributed, 'all_reduce', all_reduce)
    return observed


@pytest.mark.parametrize('source_rank', [0, 1])
@pytest.mark.parametrize('rank', [0, 1])
@pytest.mark.parametrize('case_index', [0, 1, 2])
def test_broadcast_dispatch_source_values_and_protocol(monkeypatch, rank, source_rank, case_index):
    case = dict(broadcast_cases()['cases'][case_index], source_rank=source_rank)
    observed = mock_runtime(monkeypatch)
    result = measurement.measure_case(case, rank, rank, 2, 5, 10, 3)
    expected = True if case['tensor_dtype'] == 'torch.bool' else source_rank + 1
    initial = rank == source_rank if case['tensor_dtype'] == 'torch.bool' else rank + 1
    assert observed['broadcast'] == [(source_rank, case['tensor_shape'], initial)] * 45
    assert not observed['all_reduce']
    assert observed['barrier'] == [[rank]] * 45
    assert len(observed['synchronize']) == 45
    assert len(result['samples']) == 45
    assert sum(sample['measured'] for sample in result['samples']) == 30
    for index, sample in enumerate(result['samples']):
        assert sample['endpoint_values'] == [expected, expected]
        assert sample['event_ms'] == 0.125
        assert sample['repetition'] == index // 15
        assert sample['ordinal'] == index % 15
        assert sample['measured'] == (index % 15 >= 5)


def test_legacy_allreduce_dispatch_and_values(monkeypatch):
    case = dict(broadcast_cases()['cases'][0])
    del case['comm_func']
    case['source_rank'] = 7
    observed = mock_runtime(monkeypatch)
    result = measurement.measure_case(case, 1, 1, 2, 5, 10, 3)
    assert observed['all_reduce'] == [2] * 45
    assert not observed['broadcast']
    assert all(sample['endpoint_values'] == [3, 3] for sample in result['samples'])


@pytest.mark.parametrize('case_index', [0, 1, 2])
def test_broadcast_interior_corruption_rejected(monkeypatch, case_index):
    mock_runtime(monkeypatch, corrupt=True)
    with pytest.raises(ValueError, match='values or elapsed time'):
        measurement.measure_case(broadcast_cases()['cases'][case_index], 1, 1, 2, 5, 10, 3)


@pytest.mark.parametrize('event_ms', [0, -1, float('nan'), float('inf')])
def test_invalid_elapsed_times_rejected(monkeypatch, event_ms):
    mock_runtime(monkeypatch, event_ms=event_ms)
    with pytest.raises(ValueError, match='elapsed time'):
        measurement.measure_case(broadcast_cases()['cases'][0], 0, 0, 2, 5, 10, 3)


@pytest.mark.parametrize('comm_func', ['broadcast', 'all_reduce'])
def test_rank_reports_and_max_rank_summary(monkeypatch, tmp_path, capsys, comm_func):
    cases = broadcast_cases()
    cases['cases'] = [dict(cases['cases'][0], comm_func=comm_func)]
    document = write_cases(tmp_path, cases)
    output = tmp_path / 'output'

    class CheckedPath(type(Path())):
        def resolve(self, *args, **kwargs):
            if str(self) == str(output):
                return Path('/mnt/codesign-exp/ycfeng/cpu-mocked-output')
            return super().resolve(*args, **kwargs)

    mock_runtime(monkeypatch, event_ms=1.0)
    monkeypatch.setattr(measurement, 'Path', CheckedPath)
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--cases', str(document),
                        '--output-directory', str(output), '--warmup-steps', '5',
                        '--measured-steps', '10', '--repetitions', '3'])
    monkeypatch.setenv('RANK', '0')
    monkeypatch.setenv('LOCAL_RANK', '0')
    monkeypatch.setattr(measurement.torch.cuda, 'set_device', lambda rank: None)
    monkeypatch.setattr(measurement.torch.cuda, 'get_device_name', lambda rank: 'CPU mock')
    monkeypatch.setattr(measurement.torch.cuda.nccl, 'version', lambda: (2, 28, 9))
    monkeypatch.setattr(measurement.subprocess, 'check_output', lambda *args, **kwargs: 'CPU mock')
    monkeypatch.setattr(measurement.distributed, 'init_process_group', lambda backend: None)
    monkeypatch.setattr(measurement.distributed, 'get_world_size', lambda: 2)
    monkeypatch.setattr(measurement.distributed, 'destroy_process_group', lambda: None)

    def gather(peers, report):
        peers[0] = report
        peers[1] = copy.deepcopy(report)
        peers[1]['rank'] = 1
        for sample in peers[1]['cases'][0]['samples']:
            sample['event_ms'] = 100 if not sample['measured'] else 2.0

    monkeypatch.setattr(measurement.distributed, 'all_gather_object', gather)
    assert measurement.main() == 0
    rank = json.loads((output / 'rank0.json').read_text())
    summary = json.loads((output / 'summary.json').read_text())
    prefix = 'allreduce' if comm_func == 'all_reduce' else comm_func
    key = f"{prefix}|TP|2|{cases['cases'][0]['data_size_bytes']}"
    assert rank['execution_completed'] and len(rank['cases'][0]['samples']) == 45
    assert summary['profile_table'] == {key: 2.0}
    assert summary['cases'][0]['table_key'] == key
    assert len(summary['cases'][0]['repetitions']) == 3
    assert all(row['max_rank_event_ms'] == [2.0] * 10
               for row in summary['cases'][0]['repetitions'])
    marker = 'DENSE_ALLREDUCE_MEASURED' if comm_func == 'all_reduce' else 'COLLECTIVES_MEASURED'
    assert marker in capsys.readouterr().out
