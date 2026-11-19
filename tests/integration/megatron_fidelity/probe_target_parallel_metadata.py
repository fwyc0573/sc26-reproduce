"""Verify native TP/EP metadata and target sequence-parallel autograd on CPU Gloo2."""

import argparse
from contextlib import ExitStack
from functools import wraps
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from probe_target_capture import load


def rank_probe(rank, target, directory):
    sys.path.insert(0, str(target))
    import torch
    import torch.distributed as distributed
    from torch.distributed import distributed_c10d
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel import layers, mappings
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / 'megatron-sim-engine'))
    from src.core import simu_engine
    capture = load('parallel_metadata_capture', root / 'megatron/profiler/core020_capture.py')
    cmd = load('parallel_metadata_cmd', root / 'megatron/profiler/cmd.py')

    class Command(cmd.CMD):
        def __init__(self, **kwargs):
            super().__init__(use_cuda=False, **kwargs)

    distributed.init_process_group('gloo', init_method=(directory / 'rendezvous').as_uri(),
        rank=rank, world_size=2)
    try:
        tp = distributed.group.WORLD
        expert = distributed.new_group([0, 1], backend='gloo')
        expert_tp = distributed.new_group([0, 1], backend='gloo')
        joint = distributed.new_group([0, 1], backend='gloo')
        foreign = distributed.new_group([0, 1], backend='gloo')
        originals = {name: getattr(distributed, name) for name in capture.PARALLEL_COLLECTIVES}
        c10d_originals = {name: getattr(distributed_c10d, name) for name in originals}
        aliases = {(module, name): getattr(module, name) for module in (layers, mappings)
            for name in ('dist_all_gather_func', 'dist_reduce_scatter_func')}
        calls = []

        def observe(name, function):
            @wraps(function)
            def transport(*args, **kwargs):
                result = function(*args, **kwargs)
                calls.append((name, result))
                return result
            return transport

        cases = []
        with ExitStack() as fixtures:
            fixtures.enter_context(patch.object(torch.cuda, 'synchronize', lambda: None))
            fixtures.enter_context(patch.object(torch.cuda, 'current_device', lambda: 'cpu'))
            fixtures.enter_context(patch.object(parallel_state, 'get_tensor_model_parallel_group', lambda: tp))
            fixtures.enter_context(patch.object(parallel_state, 'get_expert_model_parallel_group', lambda: expert))
            fixtures.enter_context(patch.object(parallel_state, 'get_expert_tensor_parallel_group', lambda: expert_tp))
            fixtures.enter_context(patch.object(parallel_state, 'get_expert_tensor_and_model_parallel_group', lambda: joint))
            for name, function in originals.items():
                fixtures.enter_context(patch.object(distributed, name, observe(name, function)))
            observed = {name: getattr(distributed, name) for name in originals}
            for metadata_only in (False, True):
                meter = capture.CoarseCapture(Command, 0, 'on')
                meter.rank, meter.stage = rank, 0
                meter.current = {'ordinal': 0, 'commands': []}
                meter.cmd_args.is_scaling_mode = metadata_only
                operand = torch.arange(4, dtype=torch.float32).reshape(2, 2).requires_grad_()
                with meter.parallel_collectives():
                    for phase in ('forward_step', 'backward_step'):
                        start = len(calls)
                        with meter.operation(phase, 'steady'):
                            send = torch.arange(4, dtype=torch.float32).reshape(2, 2) + rank
                            reduced = send.clone()
                            work = distributed.all_reduce(reduced, group=tp, async_op=True)
                            assert work is calls[-1][1]
                            work.wait()
                            assert torch.equal(reduced, 2 * torch.arange(4).reshape(2, 2) + 1)
                            gathered_list = [torch.empty_like(send) for _ in range(2)]
                            work = distributed.all_gather(gathered_list, send, group=tp, async_op=True)
                            assert work is calls[-1][1]
                            work.wait()
                            expected_gather = torch.cat([send - rank, send - rank + 1])
                            assert torch.equal(torch.cat(gathered_list), expected_gather)
                            gathered = torch.empty(4, 2)
                            distributed.all_gather_into_tensor(gathered, send, group=tp)
                            assert torch.equal(gathered, expected_gather)
                            scattered = torch.empty(1, 2)
                            distributed.reduce_scatter_tensor(scattered, send, group=tp)
                            assert torch.equal(scattered, reduced.chunk(2)[rank])
                            exchange = torch.arange(6, dtype=torch.float32).reshape(3, 2) + rank * 10
                            splits = [1, 2] if rank == 0 else [2, 1]
                            exchanged = torch.empty_like(exchange)
                            distributed.all_to_all_single(exchanged, exchange,
                                output_split_sizes=splits, input_split_sizes=splits, group=expert)
                            left = torch.arange(6, dtype=torch.float32).reshape(3, 2)
                            right = left + 10
                            expected = torch.cat([left[:1], right[:2]]) if rank == 0 else torch.cat([left[1:], right[2:]])
                            assert torch.equal(exchanged, expected)
                            if phase == 'forward_step':
                                output = mappings.gather_from_sequence_parallel_region(operand, group=tp)
                                assert torch.equal(output, torch.cat([operand.detach(), operand.detach()]))
                            else:
                                output.sum().backward()
                                assert torch.equal(operand.grad, torch.full_like(operand, 2.0))
                            expert_reduced = send.clone()
                            distributed.all_reduce(expert_reduced, group=expert_tp)
                            assert torch.equal(expert_reduced, reduced)
                            joint_gathered = torch.empty_like(gathered)
                            distributed.all_gather_into_tensor(joint_gathered, send, group=joint)
                            assert torch.equal(joint_gathered, gathered)
                            unclassified = torch.tensor([float(rank)])
                            distributed.all_reduce(unclassified, group=foreign)
                            assert unclassified.item() == 1.0
                        assert len(calls) - start == 9
                        command = meter.current['commands'][-1]
                        assert len(command['sub_operations']) == 8
                        if metadata_only:
                            assert all('duration=0.0,' in row for row in command['sub_operations'])
                        assert sum('group=exp,' in row for row in command['sub_operations']) == 2
                        assert sum('group=tp,' in row for row in command['sub_operations']) == 6
                        exchange_record = command['sub_operations'][4]
                        assert f'input_split_sizes={splits}' in exchange_record
                        assert f'output_split_sizes={splits}' in exchange_record
                        _, fields = simu_engine.parse_megatron_cmd(command['trace'].split(':', 2)[2])
                        predicted = []
                        with patch.object(simu_engine, 'get_comm_op_exc_time',
                                lambda **kwargs: predicted.append(kwargs) or 0.1):
                            operations = simu_engine.extract_sub_operations(fields['sub_operations'],
                                float(fields['timestamp']) - float(fields['duration']), float(fields['timestamp']),
                                float(fields['duration']), rank, False,
                                SimpleNamespace(tp_groups=[rank], exp_groups=[rank]))
                        comms = [operation for operation in operations if operation.op_kind == 'comm']
                        assert len(comms) == len(predicted) == 8
                        assert all(row['comm_group'] == [0, 1] for row in predicted)
                        requests = []
                        manager = simu_engine.TimelinesManager.__new__(simu_engine.TimelinesManager)
                        manager.cc_backend = SimpleNamespace(predict=lambda request: requests.append(request) or 0.1)
                        manager.cc_estimator = None
                        manager.mpu_info = SimpleNamespace(world_size=2)
                        manager.optimization_enabled = False
                        manager.is_moe_model = True
                        manager.comm_matching_relationship = {}
                        timeline = SimpleNamespace(wrank_id=rank,
                            stage_rank=SimpleNamespace(tp_groups=[rank], exp_groups=[rank]))
                        for operation in comms:
                            assert operation.trace_metadata['group_ranks'] == [0, 1]
                            assert manager._get_comm_matching_operation_name_and_wrank_id(
                                operation, operation.comm_func, operation.group_kind, timeline)[1] == [1 - rank]
                            manager._calculate_comm_duration([operation])
                        expected_bytes = [16, 16, 16, 16, 24, 16 if phase == 'forward_step' else 32, 16, 16]
                        assert [request.data_size_bytes for request in requests] == expected_bytes
                        cases.append({'rank': rank, 'metadata_only': metadata_only, 'phase': phase,
                            'native_calls': 9, 'captured_parallel_calls': 8,
                            'prediction_bytes': expected_bytes, 'exact_outputs_and_work_identity': True,
                            'trace': command['trace']})
                    from megatron.core.utils import get_batch_on_this_tp_rank
                    for stage in (0, 1):
                        start = len(calls)
                        tokens = torch.arange(2, dtype=torch.int64).reshape(1, 2)
                        labels = tokens + 11
                        positions = tokens + 5
                        loss_mask = torch.full((1, 2), 0.75)
                        batch = {'tokens': tokens.clone(), 'labels': labels.clone(),
                            'loss_mask': loss_mask.clone(), 'position_ids': positions.clone(),
                            'attention_mask': None} if rank == 0 else {}
                        with meter.operation('get_batch', 'steady'):
                            actual = get_batch_on_this_tp_rank(batch, has_cu_seqlens=False,
                                is_hybrid_cp=False, create_attention_mask_in_dataloader=False,
                                broadcast_src_rank=0, broadcast_group=tp, cp_size=1, tp_rank=rank,
                                micro_batch_size=1, seq_length=2, mtp_on_this_rank=False,
                                pipeline_model_parallel_size=2, is_pipeline_first_stage=stage == 0,
                                is_pipeline_last_stage=stage == 1)
                        for key, expected in ({'tokens': tokens, 'position_ids': positions} if stage == 0
                                else {'labels': labels, 'loss_mask': loss_mask}).items():
                            assert torch.equal(actual[key], expected)
                        assert len(calls) - start == 2 and all(result is None for _, result in calls[start:])
                        command = meter.current['commands'][-1]
                        assert len(command['sub_operations']) == 2
                        if metadata_only:
                            assert all('duration=0.0,' in row for row in command['sub_operations'])
                        _, fields = simu_engine.parse_megatron_cmd(command['trace'].split(':', 2)[2])
                        predicted = []
                        with patch.object(simu_engine, 'get_comm_op_exc_time',
                                lambda **kwargs: predicted.append(kwargs) or 0.1):
                            operations = simu_engine.extract_sub_operations(fields['sub_operations'],
                                float(fields['timestamp']) - float(fields['duration']), float(fields['timestamp']),
                                float(fields['duration']), rank, False, SimpleNamespace(tp_groups=[rank]))
                        comms = [operation for operation in operations if operation.op_kind == 'comm']
                        assert len(comms) == 2 and all(row['comm_group'] == [0, 1] for row in predicted)
                        requests = []
                        for operation in comms:
                            assert operation.comm_func == 'broadcast'
                            assert operation.trace_metadata['source_rank'] == 0
                            assert manager._get_comm_matching_operation_name_and_wrank_id(
                                operation, operation.comm_func, operation.group_kind, timeline)[1] == [1 - rank]
                            manager._calculate_comm_duration([operation])
                        expected_bytes = [16, 16] if stage == 0 else [16, 8]
                        assert [request.data_size_bytes for request in requests] == expected_bytes
                        assert all(request.metadata['source_rank'] == 0 for request in requests)
                        cases.append({'rank': rank, 'metadata_only': metadata_only, 'phase': 'get_batch',
                            'stage': stage, 'native_calls': 2, 'captured_parallel_calls': 2,
                            'prediction_bytes': expected_bytes, 'source_rank': 0,
                            'native_batch_tensors_exact': True, 'trace': command['trace']})
                assert all(getattr(distributed, name) is function for name, function in observed.items())
                assert all(getattr(distributed_c10d, name) is function for name, function in c10d_originals.items())
                assert all(getattr(module, name) is function for (module, name), function in aliases.items())
                assert cmd.CMD.get_current_cmd() is None
                try:
                    with meter.parallel_collectives():
                        raise RuntimeError('Injected native-scope failure')
                except RuntimeError as error:
                    assert str(error) == 'Injected native-scope failure'
                assert all(getattr(distributed, name) is function for name, function in observed.items())
                assert all(getattr(distributed_c10d, name) is function for name, function in c10d_originals.items())
                assert all(getattr(module, name) is function for (module, name), function in aliases.items())
        assert all(getattr(distributed, name) is function for name, function in originals.items())
        with (directory / f'rank{rank}.json').open('x') as stream:
            json.dump({'rank': rank, 'cases': cases, 'native_calls': len(calls),
                'normal_and_exception_restoration': True, 'native_sequence_parallel_autograd_exact': True}, stream, indent=2)
    finally:
        distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-source', type=Path, required=True)
    parser.add_argument('--output-directory', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    options = parser.parse_args()
    options.output_directory.mkdir(parents=True, exist_ok=False)
    import torch
    torch.multiprocessing.spawn(rank_probe, args=(options.target_source, options.output_directory), nprocs=2, join=True)
    ranks = [json.loads((options.output_directory / f'rank{rank}.json').read_text()) for rank in range(2)]
    assert all(len(row['cases']) == 8 and row['native_calls'] == 44 for row in ranks)
    result = {'execution_completed': True, 'passed': True, 'python': sys.version, 'torch': torch.__version__,
        'cases': [case for row in ranks for case in row['cases']], 'native_calls': 88,
        'captured_parallel_calls': 80, 'native_sequence_parallel_autograd_exact': True,
        'normal_and_exception_restoration': True,
        'scope': 'Actual CPU Gloo2 TP/EP calls, unequal all-to-all splits, async work identity and target sequence-parallel autograd. Cached native aliases and parser/prediction/participants pass. CUDA timing, unequal-exchange backend fidelity and complete actual Qwen GPU simulator accuracy remain unqualified.',
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            Path(__file__), Path(__file__).resolve().parents[3] / 'megatron/profiler/core020_capture.py',
            Path(__file__).resolve().parents[3] / 'megatron/profiler/cmd.py',
            options.target_source / 'megatron/core/tensor_parallel/mappings.py']}}
    with options.report.open('x') as stream:
        json.dump(result, stream, indent=2)
    print('TARGET_PARALLEL_METADATA_PASS', 16, 88, 80, flush=True)


if __name__ == '__main__':
    main()
