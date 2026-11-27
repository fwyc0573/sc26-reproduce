"""CPU witnesses for the replay refusal and the single-card backward diagnostic."""
from contextlib import ExitStack
import json
from types import SimpleNamespace

import pytest
import torch

from dense_reduction_replay import DenseReductionCapture, DenseReductionReplay, check_local
import probe_native_backward as probe
import tensor_difference as diff


def test_refusal_reports_recorded_call_and_magnitude(tmp_path):
    capture = DenseReductionCapture(tmp_path, rank=1, step=7)
    scalar = torch.tensor([3.])
    native = torch.tensor([[4., 128.], [-0.25, 0.]], dtype=torch.bfloat16)
    capture.all_reduce(scalar, 'MAX', [1], lambda: None)
    capture.all_reduce(native, 'SUM', [1, 3], lambda: None)
    capture.finish()
    replay = DenseReductionReplay(tmp_path, rank=1, step=7)
    replay.all_reduce(scalar, 'MAX', [1])
    actual = native.clone()
    actual[0, 1], actual[1, 0] = 129., -0.1875
    before = actual.clone()
    with pytest.raises(ValueError) as caught:
        replay.all_reduce(actual, 'SUM', [1, 3])
    message = str(caught.value)
    print(message)
    stats, call = message.split('replay refused: ')[1].split('; ')
    assert call == 'rank=1 step=7 ordinal=1 members=[1, 3] op=SUM'
    assert json.loads(stats) == dict(shape=[2, 2], dtype='torch.bfloat16', elements=4,
        differing_elements=2, max_abs=1., max_rel=0.25, example=dict(index=[0, 1], actual=129., reference=128.))
    assert replay.ordinal == 1 and torch.equal(before, actual)


def test_probe_bitwise_vs_replay_equality(monkeypatch):
    monkeypatch.setattr(diff, '_BLOCK', 2)
    ref = torch.tensor([0., 1., float('nan'), 0.])
    actual = ref.clone()
    actual[0], actual[-1] = -0., 1.
    bits = diff.tensor_difference(actual, ref, bitwise=True)
    assert bits['differing_elements'] == 2 and bits['max_abs'] == 1 and bits['max_rel'] == 'inf'
    assert bits['example']['index'] == [0]
    # Same NaN payload counts as bitwise equal. Different NaN payloads are a real bit difference.
    actual.view(torch.int32)[2] ^= 1
    bits = diff.tensor_difference(actual, ref, bitwise=True)
    assert bits['differing_elements'] == 3 and bits['max_abs'] == bits['max_rel'] == 'nan'
    check_local(actual[:1], ref[:1])  # preserve signed-zero acceptance on the existing path
    with pytest.raises(ValueError, match='"differing_elements": 1'):
        check_local(ref[2:3], ref[2:3].clone())  # preserve NaN rejection


def test_policy_is_process_local_and_dispatch_is_observed(monkeypatch):
    monkeypatch.setenv(probe.ENV, '1')
    assert probe.ENV not in probe.cell_environment('default')
    assert probe.cell_environment('0')[probe.ENV] == '0'
    assert probe.os.environ[probe.ENV] == '1'
    class Backend(torch.nn.Module):
        def forward(self, x, **kwargs):
            return x

    core = SimpleNamespace(flash_attention=Backend(), fused_attention=Backend(),
                           unfused_attention=Backend(), deterministic=False)
    with ExitStack() as stack:
        calls = probe.observe_attention([core], stack)
        assert not calls
        core.fused_attention(torch.zeros([]), fused_attention_backend='sub-backend')
    assert calls == [dict(layer=0, backend='Backend', sub_backend='sub-backend', deterministic=False,
                          backend_deterministic=None)]
    core.flash_attention(torch.zeros([]))
    assert len(calls) == 1


def test_cell_summary_and_forward_confounder():
    a = torch.tensor([1., 3.])
    ref = torch.tensor([1., 2.])
    rows = {n: diff.tensor_difference(t, ref, bitwise=True) for n, t in [('a', a), ('b', ref)]}
    assert probe.gradient_summary(rows) == dict(parameters=2, elements=4, differing_elements=1,
        max_abs=1., max_rel=.5, example=dict(parameter='a', shape=[2], dtype='torch.float32',
                                              index=[1], actual=3., reference=2.))
    cells = [dict(policy=policy, verdict=verdict, forward=rows['b'], attention=[[{'deterministic': flag}]] * 2)
             for policy, verdict, flag in [('default', 'gradients_differ', False), ('0', 'gradients_bitwise_equal', True)]]
    assert probe.policy_comparison(cells) == 'only 0 produced equal gradients in this pair'
    cells[0]['forward'] = rows['a']
    assert 'cannot isolate backward' in probe.policy_comparison(cells)
