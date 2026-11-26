"""Exercise target 1F1B schedules and PP trace semantics on CPU fixtures."""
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
    parser.add_argument('--output-directory', type=Path, required=True)
    parser.add_argument('--pipeline-stages', type=int, choices=(2, 8), default=2)
    parser.add_argument('--case', help='Exercise the registered Dense TE pipeline and microbatch geometry')
    options = parser.parse_args()
    world, stages, microbatches = {2:(4,2,4), 8:(8,8,8)}[options.pipeline_stages]
    layers = stages
    if options.case:
        from target_timing_cases import get_case, training_arguments
        case = get_case(options.case)
        if not case.dense_te or case.tp != 1 or case.ep != 1:
            raise ValueError("Pipeline fixture requires a Dense TE TP1/EP1 case")
        world, stages, microbatches = case.world, case.pp, case.microbatches
        argv = training_arguments(case, None)
        layers = int(argv[argv.index('--num-layers') + 1])
    sys.path.insert(0, str(options.target_source))
    import torch
    from megatron.core import parallel_state
    from megatron.core.pipeline_parallel import schedules
    from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig
    import megatron.training.training as training

    root = Path(__file__).resolve().parents[3]
    capture = load('pipeline_schedule_capture', root / 'megatron/profiler/core020_capture.py')
    cmd = load('pipeline_schedule_cmd', root / 'megatron/profiler/cmd.py')

    class Command(cmd.CMD):
        def __init__(self, **kwargs):
            super().__init__(use_cuda=False, **kwargs)

    class Model(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.linear = torch.nn.Linear(4, 4)
            self.inputs = None
        def set_input_tensor(self, tensors):
            self.inputs = tensors[0]
        def forward(self):
            return self.linear(torch.ones(2, 1, 4) if self.inputs is None else self.inputs)
        def zero_grad_buffer(self):
            self.zero_grad()

    class Optimizer:
        def __init__(self, model):
            self.child = torch.optim.SGD(model.parameters(), lr=0.1)
        def zero_grad(self):
            self.child.zero_grad()
        def step(self):
            self.child.step()
            return True, 1.0, None

    entry = SimpleNamespace(get_batch=lambda iterator: None)
    original_batch = entry.get_batch

    def forward(iterator, model):
        assert entry.get_batch(iterator) is None
        return model(), lambda tensor: (tensor.sum(), {'loss': tensor.sum().detach()})

    def cpu_transport(communicator, **kwargs):
        calls.append(kwargs)
        shape = kwargs['tensor_shape']
        received = torch.ones(shape, requires_grad=True) if kwargs['recv_prev'] else None
        gradient = torch.ones(shape) if kwargs['recv_next'] else None
        return received, gradient, request

    zeros = torch.zeros
    def cpu_zeros(*args, **kwargs):
        if kwargs.get('device') == 'cuda':
            kwargs['device'] = 'cpu'
        return zeros(*args, **kwargs)

    def train_step(forward_step_func, data_iterator, model, optimizer, opt_param_scheduler,
                   config, forward_backward_func, iteration=None, pg_collection=None,
                   p2p_communicator=None):
        model[0].zero_grad_buffer()
        optimizer.zero_grad()
        losses = schedules.forward_backward_pipelining_without_interleaving(
            forward_step_func=forward_step_func, data_iterator=None, model=model,
            num_microbatches=microbatches, seq_length=2, micro_batch_size=1,
            pg_collection=pg_collection, p2p_communicator=p2p_communicator)
        optimizer.step()
        return losses

    options.output_directory.mkdir(parents=True, exist_ok=False)
    torch.distributed.init_process_group('gloo',
        init_method=(options.output_directory / 'rendezvous').resolve().as_uri(), rank=0, world_size=1)
    try:
        cases = []
        for rank in range(world):
            stage = rank // (world // stages)
            config = TransformerConfig(num_layers=layers, hidden_size=4, num_attention_heads=1,
                gradient_accumulation_fusion=False, deallocate_pipeline_outputs=False,
                pipeline_model_parallel_size=stages, pipeline_dtype=torch.float32)
            finalized = []
            config.finalize_model_grads_func = lambda *args, **kwargs: finalized.append(1)
            model = Model(config)
            optimizer = Optimizer(model)
            singleton = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
            pp = SimpleNamespace(size=lambda: stages, rank=lambda: stage)
            groups = ProcessGroupCollection()
            groups.tp, groups.cp, groups.pp = singleton, singleton, pp
            communicator = object.__new__(P2PCommunicator)
            communicator.config, communicator.pp_group = config, pp
            calls, request = [], object()
            meter = capture.CoarseCapture(Command, 0, 'on')
            with ExitStack() as stack:
                stack.enter_context(patch.object(training, 'train_step', train_step))
                stack.enter_context(patch.object(capture, 'get_args', lambda: SimpleNamespace(rank=rank)))
                stack.enter_context(patch.object(capture, 'get_num_microbatches', lambda: microbatches))
                stack.enter_context(patch.object(parallel_state, 'get_pipeline_model_parallel_rank', lambda: stage))
                stack.enter_context(patch.object(parallel_state, 'get_pipeline_model_parallel_world_size', lambda: stages))
                stack.enter_context(patch.object(P2PCommunicator, '_communicate', cpu_transport))
                stack.enter_context(patch.object(torch, 'zeros', cpu_zeros))
                stack.enter_context(patch.object(torch.cuda, 'synchronize', lambda: None))
                with meter.installed(entry):
                    training.train_step(forward, None, [model], optimizer, None, config, None,
                        iteration=1, pg_collection=groups, p2p_communicator=communicator)
            sample = meter.samples[0]
            assert (sample['forward_count'], sample['backward_count'], sample['optimizer_count']) == (microbatches, microbatches, 1)
            assert finalized == [1] and calls
            assert cmd.CMD.get_current_cmd() is None
            assert entry.get_batch is original_batch
            lines = meter.traces[rank]
            assert sum(':get_batch(' in line for line in lines) == microbatches
            pipeline = [line for line in lines if 'group_kind=pp' in line]
            assert len(pipeline) == 2 * microbatches * ((stage > 0) + (stage < stages - 1))
            assert all('input__shape=[2, 1, 4]' in line and 'input__dtype=torch.float32' in line for line in pipeline)
            assert all('duration=0.0' in line for line in pipeline)
            names = [line.split(':', 2)[2].split('(', 1)[0] for line in pipeline]
            states = [line.split('mg_state=')[1].split(',')[0] for line in pipeline]
            expected_names, expected_states = [], []
            def expect(name, state):
                if (name in ('recv_forward', 'send_backward') and stage == 0
                        or name in ('send_forward', 'recv_backward') and stage == stages - 1):
                    return
                expected_names.append(name)
                expected_states.append(state)
            warmup = min(stages - stage - 1, microbatches)
            for _ in range(warmup):
                expect('recv_forward', 'warmup')
                expect('send_forward', 'warmup')
            remaining = microbatches - warmup
            if remaining:
                expect('recv_forward', 'steady')
            for index in range(remaining):
                expect('send_forward', 'steady')
                expect('recv_backward', 'steady')
                expect('send_backward', 'steady')
                if index < remaining - 1:
                    expect('recv_forward', 'steady')
            for _ in range(warmup):
                expect('recv_backward', 'cooldown')
                expect('send_backward', 'cooldown')
            assert names == expected_names, (rank, names)
            assert states == expected_states, (rank, states)
            (options.output_directory / f'rank{rank}.txt').write_text('\n'.join(lines) + '\n')
            cases.append({'rank':rank, 'stage':stage, 'native_transport_calls':len(calls),
                'forward':microbatches, 'backward':microbatches, 'optimizer':1, 'pipeline_records':len(pipeline),
                'pipeline_names':names, 'pipeline_states':states, 'trace_records':len(lines)})
    finally:
        torch.distributed.destroy_process_group()
    result = {'execution_completed':True, 'passed':True, 'python':sys.version, 'torch':torch.__version__,
        'scope':'Actual target noninterleaved 1F1B forward/backward schedule and public P2P methods on CPU. Transport, groups and CUDA allocations are fixtures. No distributed numerical, timing or simulator accuracy acceptance.',
        'topology':{'world':world, 'pipeline_stages':stages, 'microbatches':microbatches}, 'cases':cases}
    with (options.output_directory / 'business.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    print('TARGET_PIPELINE_SCHEDULE_PASS', len(cases), flush=True)


if __name__ == '__main__':
    main()
