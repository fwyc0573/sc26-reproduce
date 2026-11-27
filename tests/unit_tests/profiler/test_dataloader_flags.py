"""Control the pinned setup's WORLD operand without changing the target's decision."""

from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tests/integration/megatron_fidelity'))
from target_dataloader_flags import FIELDS, capture_dataloader_flags, qualify_dataloader_flags, replay_dataloader_flags


@contextmanager
def fake_world(rank, world):
    from torch.testing._internal.distributed.fake_pg import FakeStore
    dist.init_process_group('fake', store=FakeStore(), rank=rank, world_size=world)
    try:
        yield
    finally:
        dist.destroy_process_group()


def recording(rank, sent, effective=None):
    record = dict(src=0, received=sent.copy(), effective=(sent if effective is None else effective).copy())
    if rank == 0:
        record['sent'] = sent.copy()
    return dict(logical_rank=rank, dataloader_flags=record)


@pytest.mark.parametrize('rank,world,sent,override', [
    (0, 2, [1, 0, 0], False), (0, 2, [1, 0, 0], True), (1, 2, [1, 0, 0], False),
    (1, 4, [1, 0, 1], False), (1, 4, [1, 0, 1], True),
])
def test_pinned_loader_owns_args_and_state(monkeypatch, rank, world, sent, override):
    from megatron.training import training

    # PP2 has only boundary stages. In PP4 model a receiver whose local flags
    # are (0,1,0), including a validation loader list containing just None.
    boundary = rank in (0, world - 1)
    state = NS()
    args = NS(iteration=0, consumed_train_samples=0, consumed_valid_samples=0,
              phase_transition_iterations=[], full_validation=False, multiple_validation_sets=False,
              skip_train=False, train_iters=2, eval_iters=int(not boundary), do_valid=override)
    monkeypatch.setattr(training, 'get_args', lambda: args)
    monkeypatch.setattr(training, 'get_run_config', lambda: NS(rl=NS(perform_rl_step=False)))
    monkeypatch.setattr(training, 'get_train_state', lambda: state)
    monkeypatch.setattr(training, 'build_train_valid_test_datasets', lambda provider: provider(None))
    monkeypatch.setattr(training, 'build_pretraining_data_loader', lambda dataset, _: dataset)
    allocated = []

    def cpu_tensor(values, dtype, device):
        assert values == ([1, 0, 0] if boundary else [0, 1, 0]) and device == 'cuda'
        allocated.append(torch.tensor(values, dtype=dtype))
        return allocated[-1]

    monkeypatch.setattr(training, 'torch', NS(long=torch.long, tensor=cpu_tensor, distributed=dist))

    def provider(_):
        # A nested dataset broadcast of the same dtype, size, src and group.
        flags = torch.tensor([0, 0, 0])
        assert dist.broadcast(flags, 0) is None and flags.tolist() == [0, 0, 0]
        return (object() if boundary else None, None, None)

    provider.is_distributed = True
    effective = [sent[0], int(override or sent[1]), sent[2]]
    audit = recording(rank, sent, effective)
    qualified = {'dataloader_flags_sent': sent}
    with fake_world(rank, world):
        if boundary:
            # Both PP2 boundaries already compute the same raw send on this transport.
            # Capture their actual setup, including any override, then start replay fresh.
            native = dict(logical_rank=rank)
            with capture_dataloader_flags(rank, native, device='cpu'):
                training.build_train_valid_test_data_loaders(provider)
            assert native == audit
            audit = native
            del args.do_train, args.do_test
            args.do_valid = override
            state = NS()
            allocated.clear()
        with replay_dataloader_flags(rank, audit, qualified, device='cpu'):
            loaders = training.build_train_valid_test_data_loaders(provider)
    assert (loaders[0] is not None) == boundary and loaders[1:] == ([None], None)
    assert len(allocated) == 1 and allocated[0].tolist() == sent
    assert [getattr(args, name) for name in FIELDS] == [getattr(state, name) for name in FIELDS] == effective


@pytest.mark.parametrize('fault,reason', [
    ('missing', 'native recording predates the dataloader flag record; record again'),
    ('missing qualified send', 'qualification lacks the native rank 0 flag send; qualify the new recording'),
    ('record src', 'native flag source rank is not 0'),
    ('source', 'expected source rank 0, got src=2'),
    ('group', 'expected WORLD group'),
    ('shape', 'expected shape [3]'),
    ('dtype', 'expected dtype torch.int64, got torch.int32'),
    ('device', 'expected current cuda device, got cpu'),
    ('async', 'expected synchronous broadcast'),
    ('repeat', 'repeated dataloader flag broadcast'),
    ('no call', 'unconsumed dataloader flag broadcast at end of setup'),
    ('no setup', 'unconsumed dataloader flag broadcast at end of run'),
    ('root recompute', 'recomputed rank 0 send differs from native'),
])
def test_replay_refuses_fault(monkeypatch, fault, reason):
    from megatron.training import training

    rank = 0 if fault == 'root recompute' else 1
    sent = [1, 0, 1]
    audit = recording(rank, sent)
    qualified = {'dataloader_flags_sent': sent}
    if fault == 'missing':
        del audit['dataloader_flags']
    elif fault == 'missing qualified send':
        qualified.clear()
    elif fault == 'record src':
        audit['dataloader_flags']['src'] = 2
    operand = torch.tensor([0, 1, 0], dtype=torch.int32 if fault == 'dtype' else torch.long)
    if fault == 'shape':
        operand = operand.view(1, 3)  # Right number of elements, wrong shape.
    transport_result = object()

    def setup():
        flags = operand
        if fault == 'no call':
            return
        for _ in range(2 if fault == 'repeat' else 1):
            result = dist.broadcast(flags, 2 if fault == 'source' else 0,
                                    group=object() if fault == 'group' else dist.group.WORLD,
                                    async_op=fault == 'async')
            assert result is transport_result

    monkeypatch.setattr(training, 'build_train_valid_test_data_loaders', setup)
    with fake_world(rank, 4):
        original = dist.broadcast
        def transport(*args, **kwargs):
            assert original(*args, **kwargs) is None
            return transport_result
        with patch.object(dist, 'broadcast', transport), pytest.raises(ValueError) as error:
            with replay_dataloader_flags(rank, audit, qualified, device='cuda' if fault == 'device' else 'cpu'):
                if fault != 'no setup':
                    training.build_train_valid_test_data_loaders()
        assert dist.broadcast is original
    assert str(error.value) == f'Dataloader flags rank {rank}: {reason}'
    if fault == 'root recompute':
        assert operand.tolist() == [0, 1, 0]


def test_qualification_requires_matching_native_receive():
    audits = {0: recording(0, [1, 0, 1]), 1: recording(1, [1, 1, 1])}
    with pytest.raises(ValueError) as error:
        qualify_dataloader_flags(audits)
    assert str(error.value) == 'Dataloader flags rank 1: native receive differs from rank 0 send'


def test_unconsumed_native_steps_still_refused(tmp_path):
    from target_dense_replay import replay_pipeline_inputs

    with pytest.raises(ValueError, match='^Fake pipeline schedule did not consume all native steps$'):
        with replay_pipeline_inputs(tmp_path, dict(logical_rank=1, steps=[{}, {}])):
            pass
