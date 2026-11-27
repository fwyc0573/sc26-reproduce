"""The single WORLD broadcast in the pinned Dense target's dataloader setup."""

from contextlib import contextmanager
from functools import wraps
import sys
from unittest.mock import patch

import torch


FIELDS = ('do_train', 'do_valid', 'do_test')


def require(rank, condition, reason):
    if not condition:
        raise ValueError(f'Dataloader flags rank {rank}: {reason}')


def bits(value):
    return isinstance(value, list) and len(value) == 3 and all(type(i) is int and i in (0, 1) for i in value)


def native_record(rank, audit):
    require(rank, 'dataloader_flags' in audit, 'native recording predates the dataloader flag record; record again')
    record = audit['dataloader_flags']
    require(rank, audit.get('logical_rank') == rank and isinstance(record, dict), 'invalid native rank record')
    require(rank, type(record.get('src')) is int and record['src'] == 0, 'native flag source rank is not 0')
    require(rank, bits(record.get('received')) and bits(record.get('effective')), 'invalid native received/effective flags')
    if rank == 0:
        require(rank, bits(record.get('sent')) and record['sent'] == record['received'],
                'native rank 0 send differs from its received flags')
    else:
        require(rank, 'sent' not in record, 'non-source native rank claims to have sent flags')
    return record


def qualify_dataloader_flags(audits):
    """Publish the actual source operand only after checking every bound rank audit."""
    sent = native_record(0, audits[0])['sent']
    for rank, audit in audits.items():
        require(rank, native_record(rank, audit)['received'] == sent, 'native receive differs from rank 0 send')
    return sent


def capture_dataloader_flags(rank, report, *, device='cuda'):
    record = {'src': 0}

    def capture(tensor, execute):
        if rank == 0:
            record['sent'] = tensor.tolist()
        result = execute()
        record['received'] = tensor.tolist()
        require(rank, bits(record['received']), 'invalid received flag bits')
        return result

    def finish(effective):
        report['dataloader_flags'] = dict(record, effective=effective)

    return _at_setup(rank, device, capture, finish)


def replay_dataloader_flags(rank, audit, qualified, *, device='cuda'):
    record = native_record(rank, audit)
    sent = qualified.get('dataloader_flags_sent')
    require(rank, bits(sent), 'qualification lacks the native rank 0 flag send; qualify the new recording')
    require(rank, record['received'] == sent, 'native receive differs from qualified rank 0 send')

    def deliver(tensor, execute):
        require(rank, torch.distributed.get_backend() == 'fake', 'replay requires the fake transport')
        if rank == 0:
            require(rank, tensor.tolist() == sent, 'recomputed rank 0 send differs from native')
        result = execute()
        if rank != 0:
            tensor.copy_(tensor.new_tensor(sent))
        return result

    def finish(effective):
        require(rank, effective == record['effective'], 'effective flags differ from native')

    return _at_setup(rank, device, deliver, finish)


@contextmanager
def _at_setup(rank, device, exchange, finish):
    import megatron.training.training as training

    setup = training.build_train_valid_test_data_loaders
    dist = torch.distributed
    consumed = False

    @wraps(setup)
    def loaders(*args, **kwargs):
        original = dist.broadcast

        @wraps(original)
        def broadcast(tensor, src=None, group=None, async_op=False, **extra):
            nonlocal consumed
            # Dataset construction can itself call broadcast. Only handle setup's
            # direct call on its local `flags` operand, before the target reads it.
            caller = sys._getframe(1)
            is_flags = caller.f_code is setup.__code__ and caller.f_locals.get('flags') is tensor
            del caller

            def execute():
                return original(tensor, src=src, group=group, async_op=async_op, **extra)

            if not is_flags:
                return execute()
            require(rank, not consumed, 'repeated dataloader flag broadcast')
            require(rank, src == 0 and extra.get('group_src') is None, f'expected source rank 0, got src={src}')
            require(rank, group is None or group is dist.group.WORLD, 'expected WORLD group')
            require(rank, not async_op, 'expected synchronous broadcast')
            require(rank, torch.is_tensor(tensor) and tensor.shape == (3,), 'expected shape [3]')
            require(rank, tensor.dtype == torch.long, f'expected dtype torch.int64, got {tensor.dtype}')
            require(rank, tensor.device.type == device and (
                device != 'cuda' or tensor.device.index == torch.cuda.current_device()),
                f'expected current {device} device, got {tensor.device}')
            require(rank, dist.get_rank() == rank, 'unexpected WORLD rank')
            consumed = True
            return exchange(tensor, execute)

        with patch.object(dist, 'broadcast', broadcast):
            result = setup(*args, **kwargs)
        require(rank, consumed, 'unconsumed dataloader flag broadcast at end of setup')
        resolved, state = training.get_args(), training.get_train_state()
        effective = [int(getattr(resolved, name)) for name in FIELDS]
        require(rank, effective == [getattr(state, name) for name in FIELDS],
                'target arguments and training state disagree')
        finish(effective)
        return result

    with patch.object(training, 'build_train_valid_test_data_loaders', loaders):
        yield
    require(rank, consumed, 'unconsumed dataloader flag broadcast at end of run')
