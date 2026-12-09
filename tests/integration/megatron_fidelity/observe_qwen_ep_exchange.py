"""Identify the pinned inverse-combine in a native step without waiting on its transport."""

from contextlib import contextmanager, nullcontext
from functools import wraps
from inspect import signature
from unittest.mock import patch


class ExpertExchange:
    """Mark only the native API call; validate retained operands after the step."""

    def __init__(self, targets, mark, dispatch=None):
        self.targets = {}
        self.records = {}
        self.operands = {}
        self.backend_calls = {}
        self.controls = set()
        self.calls = 0
        self.mark = mark
        self.dispatch = dispatch
        for selected, neighbor in targets:
            ordinal = selected['group_ordinal']
            self.targets[ordinal] = selected
            for ref in (selected, neighbor):
                if ref is None:
                    continue
                index = ref['group_ordinal']
                if index in self.records or ref['members'] != targets[0][0]['members']:
                    raise ValueError('Exchange targets must be distinct calls on the same expert group')
                self.records[index] = ref
        self.members = targets[0][0]['members']

    def collective(self, kind, input_, output, members, original, *, input_splits=None,
                   output_splits=None, async_op=False, **details):
        if list(members) != self.members:
            return original()
        index = self.calls
        self.calls += 1
        ref = self.records.get(index)
        if ref is None:
            return original()
        if (kind, list(input_splits) if input_splits is not None else [],
                list(output_splits) if output_splits is not None else [], async_op) != (
                ref['kind'], ref['input_splits'], ref['output_splits'], ref['async_op']):
            raise ValueError('Selected expert exchange differs from the original native call')
        label = f"qwen:ep:{ref['rank']}:{ref['step']}:{index}"
        scope = self.dispatch.exchange(label, input_, output, ref) if self.dispatch else nullcontext()
        with self.mark(label), scope as calls:
            result = original()
        if calls is not None:
            self.backend_calls[str(index)], = calls
        if index in self.targets:
            self.operands[index] = input_.detach(), output.detach()
        else:
            self.controls.add(index)
        return result

    def finish(self):
        from audit_old_dense_work import tensor_identity

        if self.controls != self.records.keys() - self.targets.keys():
            raise ValueError('Missing the next EP control call')
        if self.operands.keys() != self.targets.keys():
            raise ValueError('Native step never reached all selected expert exchanges')
        observations = {}
        for ordinal, ref in self.targets.items():
            actual = {field: tensor_identity(tensor) for field, tensor in
                      zip(('input_identity', 'output_identity'), self.operands.pop(ordinal), strict=True)}
            for field, identity in actual.items():
                for key in ('dtype', 'shape', 'raw_sha256'):
                    if identity[key] != ref[field][key]:
                        raise ValueError(f'Post-step {field} {key} differs from the historical operand')
            row = dict(actual, group_calls=self.calls, rank=ref['rank'], step=ref['step'],
                       members=self.members, group_ordinal=ordinal)
            if ordinal + 1 in self.controls:
                row['control_group_ordinal'] = ordinal + 1
            if self.dispatch is not None:
                row['backend_calls'] = {str(n): self.backend_calls[str(n)] for n in (ordinal, ordinal+1)}
            observations[str(ordinal)] = row
        return observations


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

    targets = []
    for layer in evidence:
        ref = exchange_record(layer, manifest)
        neighbor = None
        if mark_neighbor:
            neighbor, = (r for r in manifest['records'] if r['members'] == ref['members'] and
                         r['group_ordinal'] == ref['group_ordinal'] + 1)
        targets.append((ref, neighbor))
    step = training.train_step
    argspec = signature(step)
    result = {}

    @wraps(step)
    def train_step(*args, **kwargs):
        if distributed.get_rank() != ref['rank'] or argspec.bind(*args, **kwargs).arguments['iteration'] != ref['step']:
            return step(*args, **kwargs)
        if result:
            raise ValueError('Selected exchange iteration repeated')
        capture = ExpertExchange(targets, mark, dispatch)
        with capture_parallel_collectives(distributed, lambda: capture, target_parallel_groups), \
                patch_target_tp_collective_aliases(distributed):
            value = step(*args, **kwargs)
        result.update(capture.finish())
        expected = sum(r['members'] == ref['members'] for r in manifest['records'])
        if capture.calls != expected:
            raise ValueError('Native group call count differs from the original step')
        return value

    with patch.object(training, 'train_step', train_step):
        yield result
