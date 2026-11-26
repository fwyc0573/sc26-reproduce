"""Checks of the study overlay, including what the pilot may *not* identify."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

INTEGRATION = Path(__file__).resolve().parents[2] / 'integration/megatron_fidelity'


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(INTEGRATION))
    import study_cp2_placement
    return study_cp2_placement


def test_one_incompatible_parent_rejects_despite_phase_agreement(study):
    values = {('forward', 0): 4., ('forward', 1): 8.}
    run = dict(slot='s', parents=[dict(phase=p, mb=b, ms=v) for (p, b), v in values.items()])
    assert study.compatible_runs(values, [run]) == ['s']
    assert study.compatible_runs({('forward', 0): 8., ('forward', 1): 4.}, [run]) == []
    with pytest.raises(ValueError, match='incomplete marker-free parent'):
        study.compatible_runs({('forward', 1): 8.}, [run])


def test_pilot_slots_never_become_held_out_ordinals(study):
    case = study.get_case('dense_te_cp2')
    missing = study.coverage(case, {0: {1}, 3: {1}}, {0: {1}, 3: {1}})
    for rank in range(case.world):
        assert missing[rank] == dict(pool_device=list(range(5, 10)), held_device=list(range(10, 15)),
                                     held_markers=list(range(10, 15)))


def test_missing_peer_and_missing_device_role_refuse(study):
    spec = study.protocol(study.get_case('dense_te_cp2'))
    kw = dict(lanes=study.ForwardLanes.READY, holds=study.PeerHolds(), backend=None, n=1)
    with pytest.raises(ValueError, match='incomplete CP peer'):
        study.schedule_parent(spec, 'forward', 0, {0: {}, 3: {}}, {0: 0., 3: 0.}, {0: {}, 3: {}}, **kw)
    with pytest.raises(ValueError, match='incomplete or invalid forward service'):
        study.schedule_parent(spec, 'forward', 0, {0: {}, 1: {}}, {0: 0., 1: 0.}, {0: {}, 1: {}}, **kw)


def test_device_cost_unchanged_while_host_can_issue_across_a_stream_wait(study):
    from cp2_placement_graph import ATTENTION_STRATEGIES, FIELDS
    spec = study.protocol(study.get_case('dense_te_cp2'))
    table = dict.fromkeys(ATTENTION_STRATEGIES['p2p'].roles('forward', 2), 0.)
    table.update({'partial.0': 2., 'partial.1': 1.})
    inc = study.Placement('dependent', 'first', 3.).increments(1, 'forward')
    calls = []
    def price(request):
        calls.append(request.metadata['transfer_id'])
        return 1.
    def run(blocks):
        _, rows, device = study.schedule_parent(spec, 'forward', 0, {0: table, 1: table}, {0: 0., 1: 12.},
            {0: inc, 1: {}}, lanes=study.ForwardLanes.READY, holds=study.PeerHolds(drain_return=blocks),
            n=1, backend=SimpleNamespace(predict=price))
        assert device == {0: 3., 1: 3.}
        return dict(zip(FIELDS, rows[0], strict=True))
    async_wait, host_wait = run(False), run(True)
    assert async_wait['release'] == host_wait['release'] == 13.
    assert async_wait['local_ready'] == host_wait['local_ready'] == 0.
    assert async_wait['dependent_submission'] == 3. and async_wait['first_use'] == 13.
    assert host_wait['dependent_submission'] == host_wait['first_use'] == 16.
    assert calls[:2] == calls[2:] and len(set(calls)) == len(calls) // 2 == 2


def test_review_example_reaches_real_parent_marker(study):
    rows = study.counterexample(study.protocol(study.get_case('dense_te_cp2')))
    assert [(x['completion'][0], x['completion'][1], x['max_ms']) for x in rows] == [
        (16., 13., 16.), (16., 10., 16.), (19., 22., 22.), (25., 22., 25.)]


def test_v5_claiming_transferability_refused_by_formal_reader(study, tmp_path):
    from analyze_target_dense_q6 import read_formal_budget
    case = study.get_case('dense_te_cp2')
    raw = json.dumps(dict(case=case.name, qualification_sha256='a' * 64, synthetic_fixture=False,
                          transferable=True, format='qualified-cp-role-medians-v5')).encode()
    path = tmp_path / 'v5.json'; path.write_bytes(raw)
    with pytest.raises(ValueError, match='^GPU-active union budgets cannot price elapsed CP work$'):
        read_formal_budget(case, path, sha256(raw).hexdigest(), 'a' * 64)


def test_aggregate_eliminates_one_of_two_equal_issue_amounts(study):
    from cp2_placement_graph import ATTENTION_STRATEGIES
    spec = study.protocol(study.get_case('dense_te_cp2'))
    prices = dict.fromkeys(ATTENTION_STRATEGIES['p2p'].roles('forward', 2), 0.)
    prices['setup'] = 2.
    run = dict(slot='control', parents=[dict(phase='forward', mb=0, ms=45.)])
    for boundary, distribution, expected in [('post', 'first', []), ('join', 'last', ['control'])]:
        increments = study.Placement(boundary, distribution, 40.).increments(spec.invocations, 'forward')
        minimum = study.replay_floor(spec, 'forward', 0, prices, increments)
        assert study.compatible_runs({('forward', 0): minimum}, [run]) == expected
