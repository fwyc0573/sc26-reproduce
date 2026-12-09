"""Bind the rank 0 expert bucket observer to its native training step and backward."""

from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from inspect import signature
from unittest.mock import patch


@contextmanager
def observe_ready_hooks(group, parameter_names, sync_range=nullcontext):
    """Record which registration actually calls start_grad_sync for this group."""
    if set(parameter_names) != group.params:
        raise ValueError("The parameter names must cover this bucket group exactly")
    register, start = group.register_grad_ready, group.start_grad_sync
    active = ContextVar('ready_parameter', default=None)
    records = {'registrations': [], 'start_grad_sync': []}

    def record_ready(param, *args, **kwargs):
        before = group.per_param_grad_ready_counts.get(param, 0)
        event = {'parameter': parameter_names[param], 'count_before': before}
        records['registrations'].append(event)
        token = active.set(parameter_names[param])
        try:
            return register(param, *args, **kwargs)
        finally:
            active.reset(token)
            event['count_after'] = group.per_param_grad_ready_counts.get(param, 0)

    def record_start(*args, **kwargs):
        records['start_grad_sync'].append({
            'registering_parameter': active.get(),
            'counts_match': group.per_param_grad_ready_counts == group.golden_per_param_grad_ready_counts,
            'first_batch': group.is_first_batch,
        })
        with sync_range():
            return start(*args, **kwargs)

    with patch.object(group, 'register_grad_ready', record_ready), patch.object(group, 'start_grad_sync', record_start):
        yield records


@contextmanager
def observe_native_backward(training, schedules, distributed, evidence, *, mark=None, fc2_targets=(), profile_window=None, dispatch=None):
    """Collect host events from the selected backward through the end of its step."""
    if evidence['case'] != 'expert_replicas_overlap':
        raise ValueError('Expected the Qwen expert overlap operand evidence')
    rank, step = evidence['rank'], evidence['step']
    example = evidence['example']
    bucket, = (row for row in evidence['bucket_evidence']
               if row['buffer'] == 'expert' and row['bucket'] == 0)
    original_step = training.train_step
    arguments = signature(original_step)
    result = {}

    @wraps(original_step)
    def train_step(*args, **kwargs):
        bound = arguments.bind(*args, **kwargs).arguments
        if distributed.get_rank() != rank or bound['iteration'] != step:
            return original_step(*args, **kwargs)
        if result:
            raise ValueError('Selected iteration was repeated')
        chunk, = bound['model']
        (runtime_bucket, communication_group), = ((b, buf.data_parallel_group) for buf in chunk.expert_parallel_buffers
                           if distributed.get_process_group_ranks(buf.data_parallel_group) == bucket['group']
                           for b in buf.buckets if b.bucket_id == bucket['bucket'])
        from megatron.core.utils import unwrap_model

        model = unwrap_model(chunk.module)
        names = dict(model.named_parameters())
        members = [names[name] for name in bucket['parameters']]
        if [id(p) for p in members] != [id(p) for p in runtime_bucket.params_list]:
            raise ValueError('Native bucket membership or ordering differs from operand evidence')
        group, = {chunk.param_to_bucket_group[p] for p in members}
        if group.is_first_batch or set(group.golden_per_param_grad_ready_counts) != set(members):
            raise ValueError('Selected native group has no learned counts for these members')
        backward = schedules.backward_step
        calls = 0
        result.update(rank=rank, iteration=step, microbatch=example['microbatch'],
                      buffer=bucket['buffer'], bucket=bucket['bucket'], group=bucket['group'])
        with ExitStack() as observations:
            gradients = []
            sync_range = nullcontext
            if mark is not None:
                from observe_qwen_fc2_wgrad import FC2WeightGradient
                gradients = [observations.enter_context(FC2WeightGradient(model, layer, operands, mark).step())
                             for layer, operands in fc2_targets]
                result['fc2_wgrads'] = {layer['example']['layer']: gradient.result
                                       for (layer, _), gradient in zip(fc2_targets, gradients, strict=True)}

                @contextmanager
                def sync_range():
                    label = f"qwen:bucket:{rank}:{step}:{bucket['buffer']}:{bucket['bucket']}"
                    calls = result.setdefault('all_reduce', [])
                    reduce = distributed.all_reduce
                    @wraps(reduce)
                    def all_reduce(tensor, op, group, async_op):
                        if (tensor is not runtime_bucket.grad_data or not async_op or
                                distributed.get_process_group_ranks(group) != bucket['group']):
                            raise ValueError('Native all-reduce is not the selected expert bucket')
                        with mark(label + ':all_reduce'):
                            work = reduce(tensor, op=op, group=group, async_op=async_op)
                        calls.append(dict(elements=tensor.numel(), dtype=str(tensor.dtype), op=str(op)))
                        return work
                    # For coalesced DDP the NCCL launch may occur after the Python
                    # all_reduce returns, at group exit inside this outer range.
                    scope = dispatch.bucket(label, runtime_bucket.grad_data, communication_group) if dispatch else nullcontext()
                    with mark(label), patch.object(distributed, 'all_reduce', all_reduce), scope as transports:
                        yield
                    if transports is not None:
                        result['backend_call'], = transports

            @wraps(backward)
            def backward_step(*args, **kwargs):
                nonlocal calls
                mb = calls
                calls += 1
                if mb != example['microbatch']:
                    return backward(*args, **kwargs)
                if not group.is_last_microbatch:
                    raise ValueError('Selected native backward is not the DDP last microbatch')
                if profile_window is not None:
                    # Exit after train_step returns and before the FC2 and EP operand readbacks.
                    observations.enter_context(profile_window())
                events = observations.enter_context(observe_ready_hooks(group, dict(zip(members, bucket['parameters'], strict=True)), sync_range))
                result['host_events'] = events
                with ExitStack() as selected:
                    for gradient in gradients:
                        selected.enter_context(gradient.selected_backward())
                    value = backward(*args, **kwargs)
                result['registrations_at_backward_return'] = len(events['registrations'])
                result['sync_entries_at_backward_return'] = len(events['start_grad_sync'])
                return value

            observations.enter_context(patch.object(schedules, 'backward_step', backward_step))
            value = original_step(*args, **kwargs)
        if calls != example['microbatch'] + 1 or 'host_events' not in result:
            raise ValueError('Native step did not execute the selected final backward')
        if mark is not None and len(result.get('all_reduce', [])) != 1:
            raise ValueError('Expected one actual selected-bucket all-reduce inside start_grad_sync')
        result['backward_calls'] = calls
        return value

    with patch.object(training, 'train_step', train_step):
        yield result
