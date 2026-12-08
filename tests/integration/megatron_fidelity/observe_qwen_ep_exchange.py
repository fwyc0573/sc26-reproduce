"""Identify the pinned inverse-combine in a native step without waiting on its transport."""

from contextlib import contextmanager, nullcontext
from functools import wraps
from inspect import signature
from unittest.mock import patch


class ExpertExchange:
    """Mark only the native API call; validate retained operands after the step."""

    def __init__(self, record, mark, neighbor=None, dispatch=None):
        self.dispatch = dispatch
        self.backend_calls = {}
        self.record = record
        self.neighbor = neighbor
        self.neighbor_seen = False
        self.mark = mark
        self.calls = 0
        self.operands = None

    def collective(self, kind, input_, output, members, original, *, input_splits=None,
                   output_splits=None, async_op=False, **details):
        ref = self.record
        if list(members) != ref['members']:
            return original()
        selected = self.calls == ref['group_ordinal']
        adjacent = self.neighbor is not None and self.calls == self.neighbor['group_ordinal']
        if selected or adjacent:
            ref = ref if selected else self.neighbor
            if (kind, list(input_splits) if input_splits is not None else [],
                    list(output_splits) if output_splits is not None else [], async_op) != (
                    ref['kind'], ref['input_splits'], ref['output_splits'], ref['async_op']):
                raise ValueError('Selected expert exchange differs from the original native call')
            label = f"qwen:ep:{ref['rank']}:{ref['step']}:{ref['group_ordinal']}"
            scope = self.dispatch.exchange(label, input_, output, ref) if self.dispatch else nullcontext()
            with self.mark(label), scope as calls:
                result = original()
            if calls is not None:
                self.backend_calls[str(ref['group_ordinal'])], = calls
            if selected:
                self.operands = input_.detach(), output.detach()
            else:
                self.neighbor_seen = True
        else:
            result = original()
        self.calls += 1
        return result

    def finish(self):
        from audit_old_dense_work import tensor_identity

        if self.neighbor is not None and not self.neighbor_seen:
            raise ValueError('Missing the next EP control call')
        if self.operands is None:
            raise ValueError('Native step never reached the selected expert exchange')
        actual = {field: tensor_identity(tensor) for field, tensor in
                  zip(('input_identity', 'output_identity'), self.operands, strict=True)}
        self.operands = None
        for field, identity in actual.items():
            for k in ('dtype', 'shape', 'raw_sha256'):
                if identity[k] != self.record[field][k]:
                    raise ValueError(f'Post-step {field} {k} differs from the historical operand')
        return dict(actual, group_calls=self.calls, rank=self.record['rank'], step=self.record['step'],
                    members=self.record['members'], group_ordinal=self.record['group_ordinal'],
                    scope='CPU API range and post-step operand readback only; no device completion verdict.')


def exchange_record(evidence, manifest):
    example = evidence['example']
    ordinal, = example['exact_matching_EP_group_ordinals']
    if (manifest['rank'], manifest['step'], manifest['completed']) != (evidence['rank'], evidence['step'], True):
        raise ValueError('Native exchange manifest belongs to a different rank or step')
    if example['exact_matching_EP_output_group_ordinals'] != [ordinal]:
        raise ValueError('Native send and receive identify different exchanges')
    selected, = (r for r in manifest['records'] if r['group_ordinal'] == ordinal
                  and r['kind'] == 'all_to_all'
                  and r['input_identity']['raw_sha256'] == example['reconstructed_inverse_combine_input_raw_sha256']
                  and r['output_identity']['raw_sha256'] == example['reconstructed_inverse_combine_output_raw_sha256'])
    return selected


@contextmanager
def observe_native_exchange(training, distributed, evidence, manifest, mark, *, mark_neighbor=False, dispatch=None):
    from capture_target_qwen_parallel_inputs import patch_target_tp_collective_aliases, target_parallel_groups
    from parallel_collective_replay import capture_parallel_collectives

    ref = exchange_record(evidence, manifest)
    neighbor = None
    if mark_neighbor:
        neighbor, = (r for r in manifest['records'] if r['members'] == ref['members'] and
                     r['group_ordinal'] == ref['group_ordinal'] + 1)
    step = training.train_step
    argspec = signature(step)
    result = {}

    @wraps(step)
    def train_step(*args, **kwargs):
        if distributed.get_rank() != ref['rank'] or argspec.bind(*args, **kwargs).arguments['iteration'] != ref['step']:
            return step(*args, **kwargs)
        if result:
            raise ValueError('Selected exchange iteration repeated')
        capture = ExpertExchange(ref, mark, neighbor, dispatch)
        with capture_parallel_collectives(distributed, lambda: capture, target_parallel_groups), \
                patch_target_tp_collective_aliases(distributed):
            value = step(*args, **kwargs)
        result.update(capture.finish())
        if dispatch is not None:
            result['backend_calls'] = capture.backend_calls
        if neighbor is not None:
            result['control_group_ordinal'] = neighbor['group_ordinal']
        expected = sum(r['members'] == ref['members'] for r in manifest['records'])
        if result['group_calls'] != expected:
            raise ValueError('Native group call count differs from the original step')
        return value

    with patch.object(training, 'train_step', train_step):
        yield result
