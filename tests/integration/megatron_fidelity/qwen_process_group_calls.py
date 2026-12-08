"""Mark the selected c10d method that enters the transport backend."""

from contextlib import contextmanager
from threading import get_native_id
from unittest.mock import patch


class ProcessGroupCalls:
    def __init__(self, distributed, mark, current_stream):
        self.dist = distributed
        self.mark = mark
        self.current_stream = current_stream

    @contextmanager
    def _observe(self, method, label, tensor, matches):
        calls = []
        thread = get_native_id()
        cls = self.dist.ProcessGroup
        original = getattr(cls, method)

        def dispatch(group, *args):
            if get_native_id() != thread:
                return original(group, *args)
            options = args[-1]
            if not matches(group, args) or calls:
                raise ValueError(f'Unexpected {method} arguments inside {label}')
            record = dict(method=method, thread=thread, backend=str(self.dist.get_backend(group)),
                          members=self.dist.get_process_group_ranks(group), async_op=options.asyncOp)
            if tensor.is_cuda:
                stream = self.current_stream(tensor.device)
                record.update(device=stream.device.index, stream_handle=stream.cuda_stream)
            with self.mark(label + ':' + method):
                result = original(group, *args)
            record['returns_work'] = result is not None
            calls.append(record)
            return result

        with patch.object(cls, method, dispatch):
            yield calls
        if len(calls) != 1:
            raise ValueError(f'Expected one {method} call inside {label}')

    def exchange(self, label, send, receive, ref):
        def matches(group, args):
            out, value, out_splits, in_splits, opts = args
            return (value is send and out is receive and self.dist.get_process_group_ranks(group) == ref['members']
                    and list(out_splits) == ref['output_splits'] and list(in_splits) == ref['input_splits']
                    and opts.asyncOp == ref['async_op'])
        return self._observe('alltoall_base', label, send, matches)

    def bucket(self, label, tensor, group):
        def matches(actual, args):
            tensors, opts = args
            return actual is group and len(tensors) == 1 and tensors[0] is tensor and opts.asyncOp
        return self._observe('allreduce_coalesced', label, tensor, matches)
