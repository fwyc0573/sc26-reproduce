"""Exercise the six-step diagnostic lifecycle without a GPU, including the actual target DDP hook."""

from contextlib import contextmanager
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from capture_qwen_bucket_profile import arguments, deterministic_prefix, run_prefix
from observe_qwen_bucket_backward import observe_native_backward
from observe_qwen_ep_exchange import ExpertExchange, exchange_record
from probe_qwen_autograd_bucket import probe


def exercise(plan, layers, prefix, manifest):
    evidence = layers[0]
    import torch

    argv = arguments(plan, evidence, prefix)
    assert argv[:-2] == plan['commands'][0]['training_arguments'] and argv[-2:] == ['--exit-interval', '6']
    step = evidence['step']
    completed = {}
    for rank, ref in prefix['ranks'].items():
        report, calls = {}, []
        optimizer = SimpleNamespace(step=lambda: (True, None, None))
        def train_step(iteration, optimizer):
            assert torch.are_deterministic_algorithms_enabled()
            return optimizer.step()
        training = SimpleNamespace(train_step=train_step)
        def inspect_state(inputs, fields, expected, actual):
            for key in fields:
                assert expected[key] and key not in actual
                actual[key] = expected[key]
                calls.append((inputs['iteration'], key))
        def driver():
            for i in range(step+1):
                assert training.train_step(i, optimizer)[0]
            raise SystemExit(0)
        with deterministic_prefix(training, step, ref, report, inspect_state=inspect_state):
            run_prefix(driver, report, step)
        assert training.train_step is train_step and not torch.are_deterministic_algorithms_enabled()
        assert report['native_exit_after_prefix'] and report['initial'] == ref['initial'] and report['prefix'] == ref['prefix']
        assert [i for i, name in calls] == [0, 0, 0, 0, 4, 4, 5, 5]
        completed[rank] = report['completed_iterations']

    def exit_with(code):
        raise SystemExit(code)
    for label, call, count, error in [('early', lambda: exit_with(0), step, ValueError),
            ('nonzero', lambda: exit_with(2), step+1, SystemExit), ('no_interval', lambda: None, step+1, ValueError)]:
        report = {'completed_iterations': list(range(count))}
        try:
            run_prefix(call, report, step)
        except error:
            assert 'native_exit_after_prefix' not in report
        else:
            raise AssertionError(label)

    events = []
    active = False
    @contextmanager
    def window():
        nonlocal active
        assert not active
        events.append('start')
        active = True
        try:
            yield
        finally:
            active = False
            events.append('stop')
    @contextmanager
    def mark(label):
        assert active
        events.append(label)
        yield
    class FC2:
        def __init__(self, model, evidence, operands, mark):
            layer = evidence['example']['layer'].split('.', 1)[1] + '.experts.linear_fc2'
            fc2 = model.get_submodule(layer)
            bucket, = (r for r in evidence['bucket_evidence'] if r['buffer'] == 'expert' and r['bucket'] == 0)
            weights = [name for name in bucket['parameters'] if name.rpartition('.')[0] == layer]
            assert weights and all(model.get_parameter(name) is fc2.get_parameter(name.rpartition('.')[2]) for name in weights)
            self.layer = evidence['example']['layer']
            self.result = {}
        @contextmanager
        def step(self):
            yield self
            assert not active
            events.append('post-step readback ' + self.layer)
        @contextmanager
        def selected_backward(self):
            assert active
            yield
    def observe(*args):
        return observe_native_backward(*args, mark=mark, fc2_targets=[(layer, None) for layer in layers], profile_window=window)
    with patch('observe_qwen_fc2_wgrad.FC2WeightGradient', FC2):
        observed = probe(evidence, observe=observe)
    assert events == ['start', 'qwen:bucket:0:5:expert:0', 'qwen:bucket:0:5:expert:0:all_reduce',
                      'stop', *['post-step readback ' + e['example']['layer'] for e in reversed(layers)]]
    assert observed['all_reduce'][0]['elements'] == observed['registrations_at_backward_return'] == 55
    targets = []
    for layer in layers:
        ref = exchange_record(layer, manifest)
        control, = (r for r in manifest['records'] if r['group_ordinal'] == ref['group_ordinal'] + 1 and r['members'] == ref['members'])
        targets.append((ref, control))
    ex = ExpertExchange(targets, mark)
    tensor = torch.ones(2)
    before = len(events)
    with window():
        for row in manifest['records']:
            assert ex.collective(row['kind'], tensor, tensor, row['members'], lambda: 42,
                                 input_splits=row.get('input_splits'), output_splits=row.get('output_splits'),
                                 async_op=row['async_op']) == 42
    expected_ranges = [f"qwen:ep:{r['rank']}:{r['step']}:{r['group_ordinal']}" for r in
                       sorted((r for pair in targets for r in pair), key=lambda r: r['group_ordinal'])]
    assert events[before:] == ['start', *expected_ranges, 'stop']
    return dict(native_argument_delta=argv[-2:], completed_fixture_iterations=completed, profiled_ddp_events=events[:before],
                control_ranges=expected_ranges, refused_exits=['early', 'nonzero', 'no_interval'],
                native_ddp_registrations=observed['registrations_at_backward_return'], native_ddp_transport=observed['all_reduce'],
                scope='CPU control flow and native DDP call; FC2 readback boundary, profiler, transport and prefix state reads are fixtures.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bucket-evidence', required=True, type=Path, action='append')
    for name in ('native-plan', 'prefix', 'manifest', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    opts = parser.parse_args()
    read = lambda path: json.loads(path.read_bytes())
    result = exercise(read(opts.native_plan), list(map(read, opts.bucket_evidence)), read(opts.prefix), read(opts.manifest))
    with opts.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
