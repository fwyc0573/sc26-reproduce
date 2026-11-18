"""Verify pinned native gradient bucket capture with CPU transport fixtures."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from probe_target_capture import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    sys.path.insert(0, str(options.target_source))
    import torch
    from megatron.core.distributed import param_and_grad_buffer as buffers
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig

    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / 'megatron-sim-engine'))
    from src.core import simu_engine
    capture = load('gradient_bucket_capture', root / 'megatron/profiler/core020_capture.py')
    cmd = load('gradient_bucket_cmd', root / 'megatron/profiler/cmd.py')

    class Command(cmd.CMD):
        def __init__(self, **kwargs):
            super().__init__(use_cuda=False, **kwargs)

    cases = []
    for metadata_only in (False, True):
        for overlap in (False, True):
            for average in (False, True):
                for members in ([0], [0, 2]):
                    group = object()
                    calls, waits, contexts, ready_waits = [], [], [], []
                    clock = {'seconds': 1000.0}
                    handle = SimpleNamespace(wait=lambda: waits.append('wait'))
                    @contextmanager
                    def coalescing(candidate, async_ops):
                        assert candidate is group and async_ops == overlap
                        contexts.append('enter')
                        yield handle
                        if not async_ops:
                            handle.wait()
                        contexts.append('exit')

                    def transport(tensor, op, group, async_op):
                        if metadata_only:
                            with cmd.CMD.replay_io_range(meter.cmd_args):
                                clock['seconds'] += 1.0
                            clock['seconds'] += 0.001
                        calls.append({'tensor': tensor, 'op': op, 'group': group,
                                      'async_op': async_op, 'values': tensor.clone()})
                        return None

                    event = object()
                    buckets = []
                    for index, (padded, unpadded) in enumerate(((6, 5), (10, 9))):
                        parameter = torch.nn.Parameter(torch.ones(unpadded))
                        parameter._cudagraph_wgrad_ready_event = event
                        gradients = torch.arange(1, padded + 1, dtype=torch.float32) * 2
                        buckets.append(buffers._ParamAndGradBucket([parameter], None, gradients,
                            index * 6, unpadded, 0.5, index,
                            {parameter: (index * 6, index * 6 + unpadded, index)}, []))
                    config = DistributedDataParallelConfig(overlap_grad_reduce=overlap,
                        use_distributed_optimizer=False, average_in_collective=average)
                    bucket_group = buffers._ParamAndGradBucketGroup(buckets, config, group, len(members))
                    meter = capture.CoarseCapture(Command, 0, 'on')
                    meter.rank, meter.stage = 0, 0
                    meter.current = {'ordinal': 0, 'commands': []}
                    meter.cmd_args.is_scaling_mode = metadata_only
                    with ExitStack() as stack:
                        stack.enter_context(patch.object(torch.cuda, 'synchronize', lambda: None))
                        stack.enter_context(patch.object(torch.cuda, 'current_stream',
                            lambda: SimpleNamespace(wait_event=lambda candidate: ready_waits.append(candidate))))
                        stack.enter_context(patch.object(torch.distributed, 'get_process_group_ranks',
                            lambda candidate: members if candidate is group else []))
                        stack.enter_context(patch.object(torch.distributed, 'get_rank', lambda: 0))
                        if metadata_only:
                            stack.enter_context(patch.object(cmd.time, 'perf_counter', lambda: clock['seconds']))
                        stack.enter_context(patch.object(torch.distributed, 'all_reduce', transport))
                        stack.enter_context(patch.object(buffers, '_coalescing_manager', coalescing))
                        stack.enter_context(patch.object(buffers._ParamAndGradBucketGroup, 'start_grad_sync',
                            meter.gradient_buckets(buffers._ParamAndGradBucketGroup.start_grad_sync)))
                        with meter.operation('dp_allreduce', 'finalize'):
                            clock['seconds'] += 0.001
                            if overlap:
                                bucket_group.start_grad_sync()
                                assert bucket_group.grad_reduce_handle is handle
                                bucket_group.start_grad_sync()
                            bucket_group.finish_grad_sync()
                            if overlap:
                                bucket_group.finish_grad_sync()
                            clock['seconds'] += 0.001
                    assert len(calls) == 2 and len(waits) == 1
                    assert contexts == ['enter', 'exit'] and ready_waits == [event]
                    assert bucket_group.grad_reduce_handle is None
                    expected_op = torch.distributed.ReduceOp.AVG if average else torch.distributed.ReduceOp.SUM
                    for call, bucket in zip(calls, buckets, strict=True):
                        expected = torch.arange(1, bucket.grad_data.numel() + 1, dtype=torch.float32)
                        assert call['tensor'] is bucket.grad_data and call['group'] is group
                        assert call['async_op'] == overlap and call['op'] == expected_op
                        assert torch.equal(call['values'], expected) and torch.equal(bucket.grad_data, expected)
                    command = meter.current['commands'][0]
                    subops = command['sub_operations']
                    assert len(subops) == (0 if overlap else 2)
                    predicted_bytes = []
                    if not overlap:
                        for row, bucket in zip(subops, buckets, strict=True):
                            assert f'input__shape=[{bucket.grad_data.numel()}]' in row
                            assert f'bucket_numel_unpadded={bucket.numel_unpadded}' in row
                            assert f'bucket_id={bucket.bucket_id}' in row
                            assert f'group_ranks={members}' in row and 'group=dp' in row
                            assert 'input__dtype=torch.float32' in row and 'async_op=False' in row
                            assert f'reduce_op={expected_op}' in row
                            if metadata_only:
                                assert 'duration=0.0,' in row
                        name, fields = simu_engine.parse_megatron_cmd(command['trace'].split(':', 2)[2])
                        assert name == 'dp_allreduce'
                        predicted = []
                        with patch.object(simu_engine, 'get_comm_op_exc_time',
                                lambda **kwargs: predicted.append(kwargs) or 0.1):
                            operations = simu_engine.extract_sub_operations(fields['sub_operations'],
                                float(fields['timestamp']) - float(fields['duration']), float(fields['timestamp']),
                                float(fields['duration']), 0, False, SimpleNamespace(dp_groups=[0, 1, 2, 3]))
                        comms = [operation for operation in operations if operation.op_kind == 'comm']
                        if metadata_only:
                            assert command['duration_ms'] == 4.0
                            assert abs(sum(op.duration for op in operations if op.op_kind == 'comp') - 4.0) < 0.01
                        assert len(comms) == len(predicted) == 2
                        assert all(row['comm_group'] == members for row in predicted)
                        manager = simu_engine.TimelinesManager.__new__(simu_engine.TimelinesManager)
                        manager.optimization_enabled = False
                        manager.comm_matching_relationship = {}
                        for operation in comms:
                            assert manager._get_comm_matching_operation_name_and_wrank_id(
                                operation, 'allreduce', 'dp', SimpleNamespace(wrank_id=0))[1] == members[1:]
                        predicted_bytes = [simu_engine.get_tensor_data_size(op.tensor_shape, op.tensor_dtype) for op in comms]
                        assert predicted_bytes == [24, 40]
                    assert cmd.CMD.get_current_cmd() is None
                    cases.append({'metadata_only': metadata_only, 'overlap_grad_reduce': overlap,
                        'average_in_collective': average, 'group_ranks': members,
                        'native_calls': 2, 'coalescing_waits': 1,
                        'native_scaling_and_ready_wait_preserved': True,
                        'captured_bucket_records': len(subops), 'prediction_bytes': predicted_bytes,
                        'trace': command['trace']})
    result = {'execution_completed': True, 'passed': True, 'python': sys.version,
        'torch': torch.__version__, 'cases': cases,
        'scope': 'Pinned native CPU gradient bucket methods with transport, coalescing and CUDA-stream fixtures. Synchronous bucket metadata reaches parser and participant matching with padded bytes. Overlap native calls, scaling and wait behavior are preserved; overlap metadata and timing are not qualified. Other finalization collectives, distributed reduction numerics, GPU timing and complete simulator accuracy remain unqualified.'}
    with options.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print('TARGET_GRADIENT_BUCKETS_PASS', len(cases), flush=True)


if __name__ == '__main__':
    main()
