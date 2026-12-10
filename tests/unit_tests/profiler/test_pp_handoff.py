"""Real eight-rank PP handoffs from d10qov3, rep0, ordinal 5 (CPU replay)."""
from itertools import takewhile
from pathlib import Path
import tarfile


def test_pipeline_sends_wait_for_the_expanded_computation(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / 'tests/integration/megatron_fidelity'))
    monkeypatch.setenv('SIMULATOR_HARDWARE_TYPE', 'H800_SXM')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    from simulate_trace_step import get_case, measured_profiles, simulate

    with tarfile.open(Path(__file__).parent / 'fixtures/d10qov3_rep0_ordinal5.tar.gz') as inputs:
        inputs.extractall(tmp_path, filter='data')
    case = get_case('expert_replicas_overlap')
    with measured_profiles(True):
        result = simulate(tmp_path / 'traces', tmp_path / 'schedule', world_size=8,
                          local_size=8, pp_size=2, tp_size=1, exp_size=2,
                          microbatches=8, case=case)
    assert result['execution_completed'] and result['no_pending_work']
    ranks = {r['rank']: r for r in result['ranks']}
    verified = set()
    for source, rank in ranks.items():
        previous_stage, next_stage = case.pipeline_neighbors(source)
        for send in rank['communication']:
            if send['name'] not in ('send_forward', 'send_backward'):
                continue
            direction = send['name'].removeprefix('send_')
            destination = ranks[next_stage if direction == 'forward' else previous_stage]
            batch = send['batch_id']
            parent_name = f'{direction}_step'
            compute = iter(rank['compute'])
            parent = next(op for op in compute if (op['name'], op['batch_id']) == (parent_name, batch))
            children = list(takewhile(
                lambda op: op['name'] == 'sub_comp' and op['mg_state'] == parent['mg_state'], compute))
            assert children and children[-1]['finish_time'] <= send['join_time']
            recv, = [op for op in destination['communication'] if (op['name'], op['batch_id']) == (f'recv_{direction}', batch)]
            consumer, = [op for op in destination['compute'] if (op['name'], op['batch_id']) == (parent_name, batch)]
            assert send['finish_time'] == recv['finish_time'] <= consumer['join_time']
            verified.add((source, direction, batch))
    assert len(verified) == case.world * case.microbatches
