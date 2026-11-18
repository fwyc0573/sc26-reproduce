"""Verify target optimizer scalar capture with CPU transport fixtures."""

import argparse
from contextlib import ExitStack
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
    from megatron.core.optimizer.clip_grads import get_grad_norm_fp32, count_zeros_fp32

    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / 'megatron-sim-engine'))
    from src.core import simu_engine
    capture = load('optimizer_scalar_capture', root / 'megatron/profiler/core020_capture.py')
    cmd = load('optimizer_scalar_cmd', root / 'megatron/profiler/cmd.py')

    class Command(cmd.CMD):
        def __init__(self, **kwargs):
            super().__init__(use_cuda=False, **kwargs)

    factories = {name: getattr(torch, name) for name in ('zeros', 'tensor')}
    def cpu_factory(name):
        def allocate(*args, **kwargs):
            if kwargs.get('device') == 'cuda':
                kwargs['device'] = 'cpu'
            return factories[name](*args, **kwargs)
        return allocate

    cases = []
    for metadata_only in (False, True):
        for members in ([0, 2], [0, 1, 2, 3]):
            group, request = object(), object()
            calls = []
            def transport(tensor, op, group, async_op):
                calls.append((tensor, op, group, async_op))
                return request if async_op else None

            meter = capture.CoarseCapture(Command, 0, 'on')
            meter.rank, meter.stage = 0, 0
            meter.current = {'ordinal': 0, 'commands': []}
            meter.cmd_args.is_scaling_mode = metadata_only
            param = torch.nn.Parameter(torch.ones(4))
            param.grad = torch.tensor([1.0, 0.0, 2.0, -2.0])
            singleton = SimpleNamespace(rank=lambda: 0)
            with ExitStack() as stack:
                for name in factories:
                    stack.enter_context(patch.object(torch, name, cpu_factory(name)))
                stack.enter_context(patch.object(torch.cuda, 'synchronize', lambda: None))
                stack.enter_context(patch.object(torch.distributed, 'get_process_group_ranks', lambda candidate: members if candidate is group else []))
                stack.enter_context(patch.object(torch.distributed, 'all_reduce', meter.optimizer_collective(transport)))
                with meter.operation('optimizer_step', 'finalize'):
                    norm = get_grad_norm_fp32([param.grad], norm_type=float('inf'), grad_stats_parallel_group=group)
                    zeros = count_zeros_fp32([param], grad_stats_parallel_group=group,
                        tp_group=singleton, gtp_group=singleton)
                    tensor = torch.tensor([0.0])
                    work = torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX,
                        group=group, async_op=True)
            assert norm == 2.0 and zeros == 1
            assert len(calls) == 3 and all(row[2] is group for row in calls)
            assert calls[-1][0] is tensor and calls[-1][3] and work is request
            command = meter.current['commands'][0]
            subops = command['sub_operations']
            assert len(subops) == 3
            assert all(f'group_ranks={members}' in row and 'input__shape=[1]' in row
                       and 'comm_func=allreduce' in row and 'group=mp' in row for row in subops)
            assert ['reduce_op=RedOpType.' + op in row for row, op in zip(subops, ('MAX', 'SUM', 'MAX'), strict=True)] == [True] * 3
            assert 'input__dtype=torch.float32' in subops[0]
            assert 'input__dtype=torch.int64' in subops[1]
            if metadata_only:
                assert all('duration=0.0,' in row for row in subops)
            assert cmd.CMD.get_current_cmd() is None
            name, fields = simu_engine.parse_megatron_cmd(command['trace'].split(':', 2)[2])
            assert name == 'optimizer_step'
            predicted = []
            with patch.object(simu_engine, 'get_comm_op_exc_time',
                    lambda **kwargs: predicted.append(kwargs) or 0.1):
                operations = simu_engine.extract_sub_operations(fields['sub_operations'],
                    float(fields['timestamp']) - float(fields['duration']), float(fields['timestamp']),
                    float(fields['duration']), 0, False, SimpleNamespace(mp_groups=[0, 2]))
            comms = [op for op in operations if op.op_kind == 'comm']
            assert len(comms) == len(predicted) == 3
            assert all(row['comm_group'] == members for row in predicted)
            requests = []
            manager = simu_engine.TimelinesManager.__new__(simu_engine.TimelinesManager)
            manager.cc_backend = SimpleNamespace(predict=lambda request: requests.append(request) or 0.1)
            manager.cc_estimator = None
            manager.mpu_info = SimpleNamespace(world_size=4)
            manager.optimization_enabled = False
            manager.is_moe_model = False
            manager.comm_matching_relationship = {}
            timeline = SimpleNamespace(wrank_id=0, stage_rank=SimpleNamespace(mp_groups=[0, 2]))
            for operation in comms:
                assert operation.trace_metadata['group_ranks'] == members
                assert manager._get_comm_matching_operation_name_and_wrank_id(
                    operation, 'allreduce', 'mp', timeline)[1] == members[1:]
                manager._calculate_comm_duration([operation])
            assert [request.data_size_bytes for request in requests] == [4, 8, 4]
            assert all(list(request.comm_group) == members for request in requests)
            cases.append({'metadata_only': metadata_only, 'group_ranks': members,
                'native_calls': len(calls), 'grad_norm': norm, 'num_zeros': zeros,
                'async_work_identity_preserved': True, 'trace': command['trace'],
                'parser_comm_records': len(comms), 'prediction_request_bytes': [4, 8, 4],
                'parser_prediction_and_matching_groups_exact': True})
    result = {'execution_completed': True, 'passed': True, 'python': sys.version,
        'torch': torch.__version__, 'cases': cases,
        'scope': 'Actual target gradient infinity norm and zero-count functions on CPU, with transport and CUDA factories as fixtures. Actual native groups survive CMD capture, parser, prediction requests and participant matching. Distributed numerical reduction, GPU timing and complete DP/MP simulator accuracy remain unqualified.'}
    with options.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print('TARGET_OPTIMIZER_COLLECTIVES_PASS', len(cases), flush=True)


if __name__ == '__main__':
    main()
